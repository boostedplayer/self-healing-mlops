"""network disable docker sanbox for safely executing ML training scripts"""
from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable
import uuid
import docker
from docker.errors import DockerException

SANDBOX_IMAGE = "ml-sandbox:latest"
SANDBOX_RUNS_DIR = Path("sandbox_runs")


@dataclass
class SandboxResult:
    run_id:str
    success:bool
    exit_code:int
    duration_sec:float
    logs: list[str] =field(default_factory=list)
    metrics: dict[str,Any] = field(default_factory=dict)
    model_path : Path | None = None
    output_dir : Path | None = None
    error: str | None = None

def run_in_sandbox(
        training_code:str,
        data_dir:Path = Path("data"),
        timeout_sec: int = 120,
        log_callback: Callable[[str],None] | None = None
) -> SandboxResult:
    """
        Executes `training_code` inside an isolated, network-disabled Docker container.

    Contract for training_code inside the container:
      - Reads datasets from: /workspace/data/
      - Saves metrics JSON to: /workspace/output/metrics.json
      - Saves trained model to: /workspace/output/model.joblib
    """

    run_id = f"run_{uuid.uuid4().hex[:10]}"
    run_root = (SANDBOX_RUNS_DIR/run_id).resolve()
    #this gonna look like this sandbox_runs/run_9f3a1c8b2e
    #.resolve() converts that relative path into a clean abs path.

    code_dir = run_root/"code"
    output_dir = run_root/"output"
    code_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True) 
    #automatically creates any missing parent folder, and dont raise error if the dir already exits

    script_path = code_dir/"train.py"
    script_path.write_text(training_code,encoding="utf-8")

    client = docker.from_env()
    container = None
    logs: list[str] = []
    start_time = time.monotonic()

    try:
        container = client.containers.run(
            image=SANDBOX_IMAGE,
            command=['python',"/workspace/code/train.py"],
            detach=True,
            network_mode="none",
            mem_limit="1g",
            nano_cpus=1_000_000_000,
            pids_limit=64,
            cap_drop=['ALL'],
            security_opt=["no-new-privileges:true"], 
            volumes={
                str(data_dir.resolve()): {"bind": "/workspace/data", "mode": "ro"},
                str(code_dir.resolve()): {"bind": "/workspace/code", "mode": "ro"},
                str(output_dir.resolve()): {"bind": "/workspace/output", "mode": "rw"},
            },

        )

        def _stream_log()->None:
            for chunk in container.logs(stream=True,follow=True):
                line = chunk.decode("utf-8",errors="replace").rstrip()
                if line:
                    logs.append(line)
                    if log_callback:
                        log_callback(line)

        #Connects to the running container's log stream (stream=True) and keeps listening until the container exits (follow=True).
        #Docker yields raw bytes chunks (chunk).decoding converts it into python str
        #when follow = true it cant be run on the main thread as main thread has to do other things as well

        log_thread = threading.Thread(target=_stream_log,daemon=True)
        log_thread.start()

        #Runs _stream_log on a separate background thread so log reading happens concurrently while your main thread watches container execution/timeouts.
        #daemon=True means Python will not wait forever on this thread if the main process exits unexpectedly.

        try: 
            wait_result = container.wait(timeout=timeout_sec)
            exit_code = int(wait_result.get("StatusCode",-1))
        except Exception:
            container.kill()
            return SandboxResult(
                run_id=run_id,
                success=False,
                exit_code=-1,
                duration_sec=round(time.monotonic()-start_time,2),
                logs=logs,
                output_dir=output_dir,
                error=f"sandbox execution timed out after {timeout_sec}s and was killed"
            )
        log_thread.join(timeout=5)
        duration = round(time.monotonic()-start_time,2)

        if exit_code != 0:
            return SandboxResult(
                run_id=run_id,
                success=False,
                exit_code=exit_code,
                duration_sec=duration,
                logs=logs,
                output_dir=output_dir,
                error=f"Script exited with non-zero status code {exit_code}.",
            )
        metrics_file = output_dir/"metrics.json"
        model_file = output_dir/"model.joblib"

        if not metrics_file.exists():
            return SandboxResult(
                run_id=run_id,
                success=False,
                exit_code=exit_code,
                duration_sec=duration,
                logs=logs,
                output_dir=output_dir,
                error="Script succeeded but did not produce /workspace/output/metrics.json.",
            )

        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        return SandboxResult(
            run_id=run_id,
            success=True,
            exit_code=0,
            duration_sec=duration,
            logs=logs,
            metrics=metrics,
            model_path=model_file if model_file.exists() else None,
            output_dir=output_dir,
        )

    except DockerException as exc:
        return SandboxResult(
            run_id=run_id,
            success=False,
            exit_code=-1,
            duration_sec=round(time.monotonic()-start_time,2),
            logs=logs,
            output_dir=output_dir,
            error=f"docker error : {exc}"
        )
    finally:
        if container is not None:
            try:
                container.remove(force=True)
            except Exception:
                pass