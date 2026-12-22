# activate the NPU simulation environment: source $NPU/npu_env.sh
export PATH=${NPU:-$HOME/npu}/envs/sim/bin:$PATH
export CONDA_PREFIX=${NPU:-$HOME/npu}/envs/sim
export APPTAINER_CACHEDIR=${NPU:-$HOME/npu}/cache
export NPU=${NPU:-$HOME/npu} CHIP=${NPU:-$HOME/npu}/chip3
export LC_ALL=C.UTF-8 PYTHONIOENCODING=utf-8
ulimit -c 0
