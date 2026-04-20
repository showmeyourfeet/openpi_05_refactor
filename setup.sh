#!/bin/bash
# ============================================================
# OpenPI 0.5 Refactor — 一键环境配置脚本
# 用法: bash setup.sh
# ============================================================
set -euo pipefail

# 颜色输出
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

info()  { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# 确保在项目根目录执行
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -f "pyproject.toml" ]; then
    error "未找到 pyproject.toml，请在项目根目录运行此脚本"
fi

# ----------------------------------------------------------
# 1. 检查 uv 是否安装
# ----------------------------------------------------------
info "检查 uv ..."
if ! command -v uv &> /dev/null; then
    warn "未检测到 uv，正在安装 ..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # 让当前 shell 能找到 uv
    export PATH="$HOME/.local/bin:$PATH"
    if ! command -v uv &> /dev/null; then
        error "uv 安装失败，请手动安装: https://docs.astral.sh/uv/getting-started/installation/"
    fi
    info "uv 安装成功"
else
    info "uv 已安装: $(uv --version)"
fi

# ----------------------------------------------------------
# 2. 创建虚拟环境 + 安装依赖
# ----------------------------------------------------------
info "创建 Python 3.11 虚拟环境并安装依赖 ..."
uv venv --python 3.11
uv sync

info "依赖安装完成"

# ----------------------------------------------------------
# 3. 覆盖修改版 transformers 文件
# ----------------------------------------------------------
SITE_PACKAGES=".venv/lib/python3.11/site-packages/transformers/models"

if [ ! -d "$SITE_PACKAGES" ]; then
    error "未找到 transformers 安装目录: $SITE_PACKAGES"
fi

info "覆盖修改版 transformers 文件 (adaRMSNorm 等) ..."
cp -r transforms_replace/models/* "$SITE_PACKAGES/"
info "transformers 文件覆盖完成"

# ----------------------------------------------------------
# 4. 验证安装
# ----------------------------------------------------------
info "验证安装 ..."
uv run python -c "
import sys, os
sys.path.insert(0, os.path.dirname('$SCRIPT_DIR'))
from models.pi05_model import Pi05Model
from models.pi05_config import Pi05Config
print('  ✓ Pi05Model  OK')
print('  ✓ Pi05Config OK')
"

echo ""
info "========================================="
info "  环境配置完成！"
info "========================================="
echo ""
echo "  后续步骤:"
echo "    训练: bash start_training.sh"
echo "    日志: tensorboard --logdir ckpts/"
echo ""
