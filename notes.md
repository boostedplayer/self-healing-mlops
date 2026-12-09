PowerShell's mkdir does not accept -p (it creates parent folders automatically) and requires commas between folder names instead of spaces

mkdir docker, data, src/baseline, src/drift, src/sandbox, src/agent, src/api, src/monitor -Force

ni .env is use to create file

rmdir is use to remove directory (empty)
rm is use to remove file
rmdir -r (directory with content)
rmdir -rf (force delete directory)

docker compose config (prints whole yaml if written correct otherwise errors)

docker compose up -d --build (to run all the containers and -d is for detached mode so that we can access terminal as it return prompt otherwise it take over with logs of containers running, using -d containers start silently, --build is use when custom build you are using like we did for mlflow container.)

docker compose ps (to check running containers)

pip install -r requirements.txt (-r makes it open requirements.txt and install every package listed inside it, without -r it search for package called requirement.txt)

init.py files make treat the folder as python package, it becomes importable module.

rng = np.random.default_rng(seed)
mordern generator object which has many sampling methods

rng.normal(...), rng.integers(...), rng.binomial(...), rng.choice(...) .random(...)

When you run DATA_DIR.mkdir(parents=True, exist_ok=True), it creates a folder named data/ in your current working directory (and doesn't fail if data/ already exists).

running a module inside a package from your project root, you use python -m src.baseline.generate_data (dot-separated module path, no .py extension).

dockerfile -> lightweight isolated linux container env.
can restrict network like this docker build --network none

linux image will come up with preinstalled python 3.12 -slim helps in keeping the package small and avoid unnecessary os packages.

Image = a read-only template
Container = a running instance of that image

Dockerfile → docker build → IMAGE → docker push → Registry (Docker Hub)
                                        ↓
                              docker pull (on another machine)
                                        ↓
                              docker run → CONTAINER  
libgomp1 (GNU OpenMP runtime), a low-level C/C++ library required by multi-threaded tree libraries like XGBoost and LightGBM on Linux.

chown -> change owner
-R apply these change recursively to all the inner directories
file create by mkdir where for the root, then we set them to sanboxuser.

RUN useradd --create-home --shell /bin/bash sandboxuser \
    && mkdir -p /workspace/data /workspace/code /workspace/output \
    && chown -R sandboxuser:sandboxuser /workspace

USER sandboxuser
switches the active container user from to sandboxuser for all following dockerfile
WORKDIR /workspace
set as the default current directory when the container starts or when commands run without an explicit path

docker build -t ml-sandbox:latest -f docker/Dockerfile.sandbox .

docker build: Tells Docker to compile a container image from a Dockerfile and its build instructions.
-t ml-sandbox:latest (--tag): Names and versions the resulting image.
ml-sandbox is the repository/image name (a clear identifier for your machine learning sandbox). after : is the tag.
-f docker/Dockerfile.sandbox (--file): Points Docker to a custom-named Dockerfile at docker/Dockerfile.sandbox instead of looking for a plain Dockerfile in the root folder.
. (build context): Sets the current folder as the build context—the set of files and subdirectories Docker can access during the build (for example, if you later add COPY instructions to bring local files into the image).

dockerfile(recipe) -> docker build(makes it image) -> docker run (makes it container)

Dockerfile: The text instructions (FROM, RUN, USER, WORKDIR, ENV).
Line break (\): Space before \, nothing after \

@dataclass turns SandboxResult into a structured return object that holds the outcome of a single sandbox execution run—