#!/usr/bin/env bash
# ============================================================
# 一键安装常用命令行工具：zsh(+oh-my-zsh) / codex / claude code / gemini
#
# 适用：Ubuntu / Debian（x86_64、arm64），需要 root 或 sudo。
# 幂等：可重复执行，已经装好的会跳过。
#
# 用法：
#   bash install_cli_tools.sh                # 全部安装
#   bash install_cli_tools.sh zsh claude     # 只装指定的几个
#   bash install_cli_tools.sh -h
#
# 做了什么：
#   1. apt 安装 zsh / git / curl 等依赖
#   2. 安装 oh-my-zsh 和 zsh-autosuggestions / zsh-syntax-highlighting 插件，
#      并把 zsh 设为默认 shell。已有的 ~/.zshrc 只会在 plugins=(...) 里补上
#      缺少的插件名，其余内容不动，改之前自动备份
#   3. 没有 Node.js >= 20 时，下载官方预编译包到 $INSTALL_DIR/node<大版本>
#   4. npm install -g 安装 codex / claude / gemini
#   5. 把命令软链到 $BIN_DIR，bash / zsh 都能直接用，不用往 rc 文件里加 PATH
#
# 可选环境变量：
#   http_proxy / https_proxy   访问外网的代理。设置了就用，不设置就直连
#   INSTALL_DIR    Node.js 安装目录的上级，默认 ~/opt/external
#                  全部装完约占 1G，/ 盘小的机器请指到大盘；
#                  多人共用的机器请指到公共目录（如 /opt），否则其他用户访问不到
#   BIN_DIR        命令软链接目录，默认 /usr/local/bin
#   NODE_MAJOR     需要新装 Node.js 时使用的大版本，默认 24
#   NODE_MIRROR    Node.js 下载源，默认 https://nodejs.org/dist
#   NPM_REGISTRY   npm 源，默认使用 npm 自身配置
# ============================================================
set -euo pipefail

# ---------- 0. 配置 ----------
# 通过 npm 安装的工具，格式：命令名=npm 包名。要加新工具，在这里加一行即可。
NPM_TOOLS=(
    "codex=@openai/codex"
    "claude=@anthropic-ai/claude-code"
    "gemini=@google/gemini-cli"
)

# oh-my-zsh 第三方插件，格式：插件名=git 仓库地址。
# zsh-syntax-highlighting 要求排在 plugins 的最后，所以放在末尾。
ZSH_PLUGINS=(
    "zsh-autosuggestions=https://github.com/zsh-users/zsh-autosuggestions.git"
    "zsh-syntax-highlighting=https://github.com/zsh-users/zsh-syntax-highlighting.git"
)

INSTALL_DIR="${INSTALL_DIR:-$HOME/opt/external}"
BIN_DIR="${BIN_DIR:-/usr/local/bin}"
NODE_MAJOR="${NODE_MAJOR:-24}"
NODE_MIRROR="${NODE_MIRROR:-https://nodejs.org/dist}"
MIN_NODE_MAJOR=20    # gemini-cli 要求 Node.js >= 20，三个工具里最高

log()  { echo "==> $*"; }
info() { echo "    $*"; }
warn() { echo "    [警告] $*" >&2; }
die()  { echo "错误: $*" >&2; exit 1; }

usage() {
    # 直接打印文件头部的注释块
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

as_root() {
    if [ "$(id -u)" -eq 0 ]; then
        "$@"
    else
        command -v sudo >/dev/null 2>&1 || die "需要 root 权限：请用 root 运行，或先安装 sudo"
        # -E 保留代理等环境变量；-H 让 HOME 指向 root，避免在当前用户的 ~/.npm 里留下 root 属主的文件
        sudo -E -H "$@"
    fi
}

# run_in <目录> <命令...>：目录可写就直接执行，否则提权执行
run_in() {
    local dir="$1"
    shift
    if [ -w "$dir" ]; then "$@"; else as_root "$@"; fi
}

# 把命令软链到 BIN_DIR
link_bin() {
    local target="$1"
    run_in "$BIN_DIR" ln -sfn "$target" "$BIN_DIR/$(basename "$target")"
    hash -r
}

# ---------- 1. 解析参数 ----------
ALL_TARGETS=(zsh)
for item in "${NPM_TOOLS[@]}"; do
    ALL_TARGETS+=("${item%%=*}")
done

TARGETS=()
for arg in "$@"; do
    case "$arg" in
        -h|--help)
            usage
            exit 0
            ;;
        *)
            [[ " ${ALL_TARGETS[*]} " == *" $arg "* ]] || die "不认识的工具: $arg（可选: ${ALL_TARGETS[*]}）"
            TARGETS+=("$arg")
            ;;
    esac
done
if [ ${#TARGETS[@]} -eq 0 ]; then
    TARGETS=("${ALL_TARGETS[@]}")
fi

want() { [[ " ${TARGETS[*]} " == *" $1 "* ]]; }

want_npm_tools() {
    local item
    for item in "${NPM_TOOLS[@]}"; do
        if want "${item%%=*}"; then return 0; fi
    done
    return 1
}

node_ok() {
    command -v node >/dev/null 2>&1 && command -v npm >/dev/null 2>&1 \
        && [ "$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)" -ge "$MIN_NODE_MAJOR" ]
}

# 命令存在且能跑起来才算装好。只看命令文件在不在是不够的：
# 比如 claude 的安装脚本没执行时，留下的是一个一运行就报错的占位文件。
tool_ok() {
    command -v "$1" >/dev/null 2>&1 && "$1" --version >/dev/null 2>&1
}

# ---------- 2. 环境检查 ----------
command -v apt >/dev/null 2>&1 || die "未找到 apt，本脚本只支持 Ubuntu / Debian"
[ -d "$BIN_DIR" ] || die "BIN_DIR 不存在: $BIN_DIR"

case ":$PATH:" in
    *":$BIN_DIR:"*) BIN_DIR_IN_PATH=1 ;;
    *)              BIN_DIR_IN_PATH=0; export PATH="$BIN_DIR:$PATH" ;;
esac

if [ -n "${NPM_REGISTRY:-}" ]; then
    export npm_config_registry="$NPM_REGISTRY"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

log "当前用户: $(id -un)，准备安装: ${TARGETS[*]}"
if [ -n "${https_proxy:-}${http_proxy:-}" ]; then
    info "使用代理: 是（来自 http_proxy / https_proxy）"
else
    info "使用代理: 否（直连）"
fi

# ---------- 3. apt 依赖 ----------
install_apt_deps() {
    local pkgs=(curl ca-certificates) missing=() pkg

    if want zsh; then
        pkgs+=(zsh git)
    fi
    if want_npm_tools && ! node_ok; then
        pkgs+=(xz-utils)    # 解压 Node.js 的 .tar.xz
    fi

    for pkg in "${pkgs[@]}"; do
        if ! dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null | grep -q '^install ok installed$'; then
            missing+=("$pkg")
        fi
    done

    log "检查 apt 依赖: ${pkgs[*]}"
    if [ ${#missing[@]} -eq 0 ]; then
        info "均已安装，跳过"
        return 0
    fi

    info "需要安装: ${missing[*]}"
    as_root env DEBIAN_FRONTEND=noninteractive apt update
    as_root env DEBIAN_FRONTEND=noninteractive apt install -y "${missing[@]}"
}

# ---------- 4. zsh + oh-my-zsh ----------
# 在 ~/.zshrc 的 plugins=(...) 里启用一个插件，只改这一行
enable_zsh_plugin() {
    local name="$1" zshrc="$HOME/.zshrc" hit lineno enabled

    hit="$(grep -n -m 1 '^plugins=([^)]*)' "$zshrc" || true)"
    if [ -z "$hit" ]; then
        warn "$zshrc 里没找到写在一行内的 plugins=(...)，请手动把 $name 加进 plugins"
        return 0
    fi

    lineno="${hit%%:*}"
    enabled="${hit#*plugins=(}"
    enabled="${enabled%%)*}"
    if [[ " $enabled " == *" $name "* ]]; then
        info "插件 $name 已启用"
        return 0
    fi

    # --follow-symlinks：.zshrc 是软链（比如指向 dotfiles 仓库）时，改它指向的文件，而不是把软链替换成普通文件
    sed -i --follow-symlinks -E "${lineno}s/^plugins=\(([^)]*)\)/plugins=(\1 $name)/" "$zshrc"
    info "已在 ~/.zshrc 启用插件 $name"
}

setup_zsh() {
    local zsh_path user current_shell item name dir backup

    log "配置 zsh + oh-my-zsh"
    info "$(zsh --version)"

    if [ -d "$HOME/.oh-my-zsh" ]; then
        info "已存在 ~/.oh-my-zsh，跳过"
    else
        git clone --depth=1 https://github.com/ohmyzsh/ohmyzsh.git "$HOME/.oh-my-zsh"
    fi

    # 没有 .zshrc 才用模板生成。已有的先留一份原件，后面如果真改动了它就存成备份
    if [ -f "$HOME/.zshrc" ]; then
        cp "$HOME/.zshrc" "$TMP_DIR/zshrc.orig"
        info "已存在 ~/.zshrc，只补缺少的插件名，其余不动"
    else
        cp "$HOME/.oh-my-zsh/templates/zshrc.zsh-template" "$HOME/.zshrc"
        info "已生成 ~/.zshrc"
    fi

    for item in "${ZSH_PLUGINS[@]}"; do
        name="${item%%=*}"
        dir="$HOME/.oh-my-zsh/custom/plugins/$name"
        if [ -d "$dir" ]; then
            info "插件 $name 已下载，跳过"
        else
            git clone --depth=1 "${item#*=}" "$dir"
        fi
        enable_zsh_plugin "$name"
    done

    if [ -f "$TMP_DIR/zshrc.orig" ] && ! cmp -s "$TMP_DIR/zshrc.orig" "$HOME/.zshrc"; then
        backup="$HOME/.zshrc.bak.$(date +%Y%m%d_%H%M%S)"
        cp "$TMP_DIR/zshrc.orig" "$backup"
        info "~/.zshrc 改动前的版本已备份到 $backup"
    fi

    zsh_path="$(command -v zsh)"
    user="$(id -un)"
    current_shell="$(getent passwd "$user" | cut -d: -f7)"
    if [ "$current_shell" = "$zsh_path" ]; then
        info "默认 shell 已是 zsh"
    elif as_root chsh -s "$zsh_path" "$user"; then
        info "默认 shell 已改为 $zsh_path（重新登录后生效）"
    else
        warn "chsh 失败，默认 shell 未修改，可手动执行: exec zsh"
    fi
}

# ---------- 5. Node.js ----------
ensure_node() {
    local node_home arch base sums tarball

    log "检查 Node.js（要求 >= $MIN_NODE_MAJOR）"
    if node_ok; then
        info "已有 Node.js $(node -v): $(command -v node)，直接复用"
        return 0
    fi

    node_home="$INSTALL_DIR/node$NODE_MAJOR"
    if [ -x "$node_home/bin/node" ]; then
        info "已存在 $node_home，跳过下载"
    else
        case "$(uname -m)" in
            x86_64)        arch=x64 ;;
            aarch64|arm64) arch=arm64 ;;
            *)             die "不支持的 CPU 架构: $(uname -m)" ;;
        esac

        # latest-vN.x 目录下的 SHASUMS256.txt 同时给出了带具体版本号的文件名和校验和
        base="$NODE_MIRROR/latest-v$NODE_MAJOR.x"
        sums="$TMP_DIR/SHASUMS256.txt"
        curl -fsSL "$base/SHASUMS256.txt" -o "$TMP_DIR/SHASUMS256.all" \
            || die "获取 Node.js 版本信息失败: $base/SHASUMS256.txt（检查网络 / 代理 / NODE_MIRROR）"
        grep " node-v[0-9.]*-linux-$arch\.tar\.xz\$" "$TMP_DIR/SHASUMS256.all" > "$sums" \
            || die "在 $base 下没有找到 linux-$arch 的 Node.js 安装包"
        tarball="$(awk '{ print $2 }' "$sums")"

        info "下载 $base/$tarball"
        curl -fL --progress-bar "$base/$tarball" -o "$TMP_DIR/$tarball"
        (cd "$TMP_DIR" && sha256sum -c "$sums" >/dev/null) || die "Node.js 安装包校验失败: $tarball"

        mkdir -p "$node_home"
        # --no-same-owner：root 解压时不沿用包内的 uid，属主保持为当前用户
        tar -xJf "$TMP_DIR/$tarball" -C "$node_home" --strip-components=1 --no-same-owner
        info "已安装到 $node_home"
    fi

    link_bin "$node_home/bin/node"
    link_bin "$node_home/bin/npm"
    link_bin "$node_home/bin/npx"
    node_ok || die "Node.js 安装后仍不可用，请检查 $BIN_DIR/node 以及 PATH 中是否有更旧的 node"
    info "Node.js $(node -v)，npm $(npm -v)"
}

# ---------- 6. npm 工具 ----------
install_npm_tool() {
    local name="$1" pkg="$2" prefix

    log "安装 $name（$pkg）"
    if tool_ok "$name"; then
        info "已安装: $(command -v "$name")，跳过"
        return 0
    fi

    prefix="$(npm prefix -g)"
    # --allow-scripts：npm 12 起默认不执行包的安装脚本，而 claude 靠 postinstall 把原生二进制放到位，
    # 不放行的话装出来的 claude 无法运行。这里只放行正在安装的这个包本身，不放行它的依赖。
    # 旧版 npm 不认识这个参数，会直接忽略。
    # 单个工具失败不中断，其余的继续装，最后统一汇报。
    if run_in "$prefix/lib" env "PATH=$PATH" \
        npm install -g --no-fund --no-audit "--allow-scripts=$pkg" "$pkg"; then
        hash -r
        if ! command -v "$name" >/dev/null 2>&1; then
            link_bin "$prefix/bin/$name"
        fi
    else
        warn "$name 安装失败"
    fi
}

# ---------- 7. 执行 ----------
install_apt_deps

if want zsh; then
    setup_zsh
fi

if want_npm_tools; then
    ensure_node
    for item in "${NPM_TOOLS[@]}"; do
        if want "${item%%=*}"; then
            install_npm_tool "${item%%=*}" "${item#*=}"
        fi
    done
fi

# ---------- 8. 结果汇总 ----------
echo ""
echo "============================================================"
log "安装结果"

failed=0
npm_installed=()
for name in "${TARGETS[@]}"; do
    if tool_ok "$name"; then
        printf '    %-8s OK    %s\n' "$name" "$("$name" --version 2>/dev/null | head -n 1)"
        if [ "$name" != zsh ]; then
            npm_installed+=("$name")
        fi
    elif command -v "$name" >/dev/null 2>&1; then
        printf '    %-8s 失败  命令存在但无法运行: %s\n' "$name" "$(command -v "$name")"
        failed=1
    else
        printf '    %-8s 失败  未找到命令\n' "$name"
        failed=1
    fi
done

echo ""
if [ "$BIN_DIR_IN_PATH" -eq 0 ]; then
    warn "$BIN_DIR 不在 PATH 中，请自行加入: export PATH=\"$BIN_DIR:\$PATH\""
fi
if [ "$failed" -ne 0 ]; then
    echo "有工具安装失败，检查上面的报错（多半是网络 / 代理问题），修复后重新执行本脚本即可。" >&2
    exit 1
fi

echo "下一步："
if want zsh; then
    echo "  exec zsh        # 立刻进入 zsh；新开的终端会自动使用 zsh"
fi
if [ ${#npm_installed[@]} -gt 0 ]; then
    echo "  首次运行 ${npm_installed[*]} 时，按各自提示登录或配置 API key"
fi
echo "============================================================"
