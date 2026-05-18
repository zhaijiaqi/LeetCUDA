# shellcheck shell=bash
# paraai / bingxing2 计算节点：加载带 Nsight Compute 2024.x 的 CUDA 12.4 module，激活 conda leetcuda，并 source env_ncu.sh。
# 默认 nvcc 仍为你登录时的配置；仅在需要 profile 时 source 本文件。
#
#   source ~/program/LeetCUDA/kernels/nvidia-nsight/init_ncu_paraai.sh
#
# 若集群调整 module 名，可覆盖后再 source：
#   export PARAAI_CUDA_MODULE=compilers/cuda/12.4

if [ -n "${BASH_VERSION:-}" ] && [ "${BASH_SOURCE[0]:-}" = "${0:-}" ]; then
  printf '%s\n' "[init_ncu_paraai] 请使用: source ${BASH_SOURCE[0]}" >&2
  exit 2
fi

if ! declare -F module >/dev/null 2>&1; then
  printf '%s\n' "[init_ncu_paraai] 未检测到 Environment Modules（module 命令）。请先 login 到计算节点或 source 集群提供的 modules 初始化脚本。" >&2
  return 1 2>/dev/null || exit 1
fi

module load "${PARAAI_CUDA_MODULE:-compilers/cuda/12.4}"

_CONDA_SH=""
for _candidate in \
  "/home/bingxing2/apps/miniforge3/24.1.2/etc/profile.d/conda.sh" \
  "${MINIFORGE_HOME:+$MINIFORGE_HOME/etc/profile.d/conda.sh}" \
  "${HOME}/miniforge3/etc/profile.d/conda.sh" \
  "${HOME}/mambaforge/etc/profile.d/conda.sh"; do
  [ -n "$_candidate" ] && [ -f "$_candidate" ] && { _CONDA_SH="$_candidate"; break; }
done
if [ -z "$_CONDA_SH" ]; then
  printf '%s\n' "[init_ncu_paraai] 未找到 conda.sh（miniforge）。请设置 MINIFORGE_HOME 或编辑本脚本中的路径。" >&2
  return 1 2>/dev/null || exit 1
fi
# shellcheck source=/dev/null
source "$_CONDA_SH"
unset _CONDA_SH _candidate
conda activate leetcuda

_INIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${_INIT_DIR}/env_ncu.sh"
unset _INIT_DIR

printf '%s\n' "[init_ncu_paraai] CUDA_HOME=${CUDA_HOME:-}" >&2
printf '%s\n' "[init_ncu_paraai] $(command -v ncu) -> $(ncu --version 2>&1 | head -n1)" >&2
