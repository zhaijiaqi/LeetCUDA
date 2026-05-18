# shellcheck shell=bash
# LeetCUDA: 在 GPU 节点上 source 本文件，把 PATH 指到「较新」的 ncu，避免 PATH 里只有 2021.x 老版本导致与 R535+ / CUDA 12 不兼容。
#
# 若直接执行而非 source，会提示并退出（避免子 shell 里改 PATH 无效）。
if [ -n "${BASH_VERSION:-}" ] && [ "${BASH_SOURCE[0]:-}" = "${0:-}" ]; then
  printf '%s\n' "[env_ncu] 请使用: source ${BASH_SOURCE[0]}" >&2
  exit 2
fi
#
# 用法:
#   source /path/to/LeetCUDA/kernels/nvidia-nsight/env_ncu.sh
#   ncu --version
#   ncu --set full --export report python relu_learn.py   # 若 Python 起子进程 launch kernel，可加: --target-processes all
#
# 若已安装到固定目录，可优先指定（跳过自动探测）:
#   export NSIGHT_COMPUTE_INSTALL_DIR=/opt/nvidia/nsight-compute/2024.3.2
#   source .../env_ncu.sh

_env_ncu_msg() { printf '%s\n' "$*" >&2; }

_env_ncu_uname_m="$(uname -m 2>/dev/null || echo unknown)"

# 按架构选择 Nsight Compute 自带的 host target 目录名（不同发行版命名略有差异，多列几个）
_env_ncu_targets_for_arch() {
  case "${_env_ncu_uname_m}" in
  aarch64 | arm64)
    printf '%s\n' "target-linux-sbsa" "target-linux-aarch64"
    ;;
  x86_64 | amd64)
    printf '%s\n' "target-linux-x64"
    ;;
  *)
    printf '%s\n' "target-linux-x64" "target-linux-sbsa"
    ;;
  esac
}

# 返回第一个存在的可执行 ncu 路径；无则失败
# 支持：独立安装 /opt/nvidia/nsight-compute/<ver>/host/target-*/ncu ，以及 CUDA Toolkit 前缀下的 bin/ncu
_env_ncu_try_root() {
  local root="$1"
  local t ncu_path
  [ -n "$root" ] || return 1
  [ -d "$root" ] || return 1
  if [ -x "${root}/bin/ncu" ]; then
    printf '%s' "${root}/bin/ncu"
    return 0
  fi
  while IFS= read -r t; do
    ncu_path="${root}/host/${t}/ncu"
    if [ -x "$ncu_path" ]; then
      printf '%s' "$ncu_path"
      return 0
    fi
  done < <(_env_ncu_targets_for_arch)
  return 1
}

_env_ncu_collect_roots() {
  local d
  if [ -n "${NSIGHT_COMPUTE_INSTALL_DIR:-}" ]; then
    printf '%s\n' "${NSIGHT_COMPUTE_INSTALL_DIR}"
  fi
  # module load compilers/cuda/12.x 后常见：CUDA_HOME 指向非 /usr/local 的 toolkit（含新版 ncu）
  if [ -n "${CUDA_HOME:-}" ] && [ -d "${CUDA_HOME}" ]; then
    printf '%s\n' "${CUDA_HOME}"
  fi
  if [ -d /opt/nvidia/nsight-compute ]; then
    for d in /opt/nvidia/nsight-compute/*; do
      [ -d "$d" ] || continue
      printf '%s\n' "$d"
    done
  fi
  # 部分集群把 ncu 随 CUDA 装在统一前缀下
  for d in /usr/local/cuda /usr/local/cuda-12 /usr/local/cuda-12.2 /usr/local/cuda-12.4; do
    [ -d "$d" ] || continue
    printf '%s\n' "$d"
  done
}

_env_ncu_version_key() {
  # ncu --version 的版本号通常在第 3 行（前两行是标题），不能只读第一行否则会变成 0.0.0 导致按路径误选 /usr/local/cuda
  local bin="$1"
  local ver
  ver="$("$bin" --version 2>/dev/null | tr '\n' ' ')"
  if [[ "$ver" =~ ([0-9]{4}\.[0-9]+\.[0-9]+) ]]; then
    printf '%s' "${BASH_REMATCH[1]}"
  else
    printf '%s' "0.0.0"
  fi
}

_env_ncu_pick_best() {
  local best="" best_key="" root ncu_path key
  while IFS= read -r root; do
    [ -n "$root" ] || continue
    ncu_path="$(_env_ncu_try_root "$root")" || continue
    key="$(_env_ncu_version_key "$ncu_path")|$root"
    if [ -z "$best" ] || [[ "$key" > "$best_key" ]]; then
      best="$ncu_path"
      best_key="$key"
    fi
  done < <(_env_ncu_collect_roots | sort -u)

  if [ -z "$best" ]; then
    return 1
  fi
  printf '%s' "$best"
}

_env_ncu_prepend_path() {
  local dir="$1"
  case ":${PATH}:" in
  *":${dir}:"*) ;;
  *) export PATH="${dir}:${PATH}" ;;
  esac
}

_env_ncu_strip_leading_cuda_lib64() {
  # 避免 /usr/local/cuda/lib64 抢在 PyTorch 自带 CUDA 之前，导致 ncu + python 初始化失败
  local part out="" IFS=':'
  local -a parts=()
  [ -z "${LD_LIBRARY_PATH:-}" ] && return 0
  IFS=':' read -r -a parts <<<"${LD_LIBRARY_PATH}"
  for part in "${parts[@]}"; do
    [[ "$part" == /usr/local/cuda/lib64 ]] && continue
    [[ "$part" == /usr/local/cuda-*/lib64 ]] && continue
    if [ -z "$out" ]; then
      out="$part"
    else
      out="${out}:${part}"
    fi
  done
  export LD_LIBRARY_PATH="$out"
}

# ---------- main ----------

if [ -n "${NSIGHT_COMPUTE_INSTALL_DIR:-}" ]; then
  _ncu="$(_env_ncu_try_root "${NSIGHT_COMPUTE_INSTALL_DIR}")" || _ncu=""
else
  _ncu="$(_env_ncu_pick_best)" || _ncu=""
fi

if [ -z "$_ncu" ]; then
  _env_ncu_msg "[env_ncu] 未找到 Nsight Compute（ncu）。请任选其一："
  _env_ncu_msg "  1) 在集群上 module/spack 加载与驱动匹配的 nsight-compute；"
  _env_ncu_msg "  2) 从 https://developer.nvidia.com/nsight-compute 下载与 GPU/驱动同代的 Linux 安装包（注意 ${_env_ncu_uname_m} 架构），安装到例如 /opt/nvidia/nsight-compute/<version>；"
  _env_ncu_msg "  3) 设置 NSIGHT_COMPUTE_INSTALL_DIR 后再次 source 本脚本。"
  unset _ncu _env_ncu_msg _env_ncu_uname_m _env_ncu_targets_for_arch _env_ncu_try_root _env_ncu_collect_roots _env_ncu_version_key _env_ncu_pick_best _env_ncu_prepend_path _env_ncu_strip_leading_cuda_lib64
  return 1 2>/dev/null || exit 1
fi

NCU_BIN="$_ncu"
if [[ "$_ncu" == */host/target-* ]]; then
  NCU_ROOT="$(cd "$(dirname "$_ncu")/../.." && pwd)"
elif [[ "$_ncu" == */bin/ncu ]]; then
  NCU_ROOT="$(cd "$(dirname "$_ncu")/.." && pwd)"
else
  NCU_ROOT="$(cd "$(dirname "$_ncu")" && pwd)"
fi
export NCU_ROOT NCU_BIN
_env_ncu_prepend_path "$(dirname "$_ncu")"

# 可选：减轻与 PyTorch CUDA runtime 的混装（仅当前 shell 生效）
if [ "${NCU_STRIP_CUDA_LIB64:-1}" = "1" ]; then
  _env_ncu_strip_leading_cuda_lib64
fi

_env_ncu_msg "[env_ncu] NCU_ROOT=${NCU_ROOT}"
_env_ncu_msg "[env_ncu] ncu -> $(command -v ncu)"
ncu --version 2>&1 | head -n 3 >&2 || true

unset _ncu _env_ncu_msg _env_ncu_uname_m _env_ncu_targets_for_arch _env_ncu_try_root _env_ncu_collect_roots _env_ncu_version_key _env_ncu_pick_best _env_ncu_prepend_path _env_ncu_strip_leading_cuda_lib64
