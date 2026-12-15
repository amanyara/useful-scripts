#!/usr/bin/env bash
# ============================================================
# 把 agy / codex / claude code 更新到最新版本
#
# 适用：Linux（x86_64、arm64）。
# 幂等：已是最新的直接跳过。没安装的工具只提示、不会替你安装
#       （安装用 install_cli_tools.sh / setup_agy_oneapi.sh）。
#
# 用法：
#   bash update_cli_tools.sh                # 三个都更新
#   bash update_cli_tools.sh codex agy      # 只更新指定的
#   bash update_cli_tools.sh -h
#
# 怎么更新取决于工具当初是怎么装的，脚本自己判断：
#   agy      自带更新器：agy update
#   claude   npm 全局包：npm install -g @anthropic-ai/claude-code@<最新版本>
#            其他情况（官方原生安装器装的）：claude update
#   codex    npm 全局包：npm install -g @openai/codex@<最新版本>
#            独立二进制，放在 <目录>/codex-<版本>/ 下、由 PATH 里的软链指过去：
#            把新版本下载到 <目录>/codex-<新版本>/，再把软链切过去。
#            旧版本目录原样保留，出问题把软链指回去就能回滚
#
# 可选环境变量：
#   http_proxy / https_proxy   访问外网的代理。设置了就用，不设置就直连
#   NPM_REGISTRY               npm 源，默认使用 npm 自身配置
#
# 踩坑记录：
#   - codex 的二进制不在 @openai/codex 主包里（主包只有一个 13K 的 node 启动器），
#     而是发布在同一个包名的 <版本>-linux-x64 / <版本>-linux-arm64 这类版本号下。
#     独立二进制方式就是直接取这个平台包，由 npm 校验完整性。
#   - 平台包里除了 bin/codex，还有 codex-resources/bwrap（沙箱）和 codex-path/rg。
#     只拷走 bin/codex 的话 codex 就没有 bwrap 可用了，所以这里整个目录都保留。
#     系统没装 bubblewrap 时 codex 仍会提示一句「could not find bubblewrap on PATH ...
#     will use the bundled bubblewrap」，这是正常的；想去掉就 apt install bubblewrap。
#   - 正在运行的进程不会被换掉，更新后要重启它们才用上新版本。
#   - 没有实测过的两处：一是「claude 不是 npm 全局包时调用 claude update」，
#     写脚本的机器访问不了 claude.ai，装不出原生版本来测；二是 agy 真的有新版本可升，
#     当时 agy 已是最新，只走到了「already on the latest version」。
# ============================================================
set -euo pipefail

# ---------- 0. 配置 ----------
ALL_TARGETS=(agy codex claude)
CODEX_PKG="@openai/codex"
CLAUDE_PKG="@anthropic-ai/claude-code"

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

# ---------- 1. 解析参数 ----------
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

if [ -n "${NPM_REGISTRY:-}" ]; then
    export npm_config_registry="$NPM_REGISTRY"
fi

# 独立二进制方式的下载暂存目录，脚本退出时清掉（包括中途失败和 Ctrl+C）
STAGE_DIR=""
cleanup() {
    if [ -n "$STAGE_DIR" ]; then rm -rf "$STAGE_DIR"; fi
}
trap cleanup EXIT

# ---------- 2. 通用函数 ----------
# 取 --version 输出第一行里的版本号，比如 "codex-cli 0.172.0" -> 0.172.0
tool_version() {
    "$1" --version 2>/dev/null | head -n 1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+[0-9A-Za-z.+-]*' | head -n 1
}

# version_ge A B：A >= B。当前版本比 latest 还新（比如装的是预览版）时不往回降
version_ge() {
    [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | tail -n 1)" = "$1" ]
}

# npm_managed <包名> <命令的真实路径>：这个命令是不是当前 npm 的全局包
npm_managed() {
    local root
    command -v npm >/dev/null 2>&1 || return 1
    root="$(npm root -g 2>/dev/null)" || return 1
    [ -n "$root" ] && [[ "$2" == "$(readlink -f "$root")/$1/"* ]]
}

# npm_latest <包名>：查询最新版本，结果放进 LATEST
npm_latest() {
    command -v npm >/dev/null 2>&1 || { warn "未找到 npm，无法查询 $1 的最新版本"; return 1; }
    LATEST="$(npm view "$1" version 2>/dev/null)" && [ -n "$LATEST" ] \
        || { warn "查询 $1 的最新版本失败（检查网络 / 代理 / NPM_REGISTRY）"; return 1; }
    info "最新: $LATEST"
}

# update_via_npm <包名> <当前版本>
update_via_npm() {
    local pkg="$1" before="$2" prefix

    npm_latest "$pkg" || return 1
    if [ -n "$before" ] && version_ge "$before" "$LATEST"; then
        return 0
    fi
    EXPECTED="$LATEST"

    prefix="$(npm prefix -g)" || return 1
    # --allow-scripts：npm 12 起默认不执行包的安装脚本，而 claude 靠 postinstall 把原生二进制放到位。
    # 只放行正在安装的这个包本身。旧版 npm 不认识这个参数，会直接忽略。
    run_in "$prefix/lib" env "PATH=$PATH" \
        npm install -g --no-fund --no-audit "--allow-scripts=$pkg" "$pkg@$LATEST" || return 1
}

# ---------- 3. 各工具的更新方式 ----------
# 约定：update_<工具> <PATH 里的路径> <真实路径> <当前版本>
#       成功（含已是最新）返回 0，失败返回非 0。知道目标版本时写进 EXPECTED，供更新后核对。

update_agy() {
    info "更新方式: agy 自带更新器"
    "$1" update || return 1
}

update_claude() {
    if npm_managed "$CLAUDE_PKG" "$2"; then
        info "更新方式: npm 全局包"
        update_via_npm "$CLAUDE_PKG" "$3" || return 1
    else
        info "更新方式: claude 自带更新器（不是当前 npm 的全局包，按官方原生安装处理）"
        "$1" update || return 1
    fi
}

update_codex() {
    if npm_managed "$CODEX_PKG" "$2"; then
        info "更新方式: npm 全局包"
        update_via_npm "$CODEX_PKG" "$3" || return 1
    elif [ -L "$1" ] && [[ "$2" =~ ^(.+)/codex-[0-9]+\.[0-9]+\.[0-9]+[^/]*/(bin/)?codex$ ]]; then
        info "更新方式: 独立二进制（${BASH_REMATCH[1]}/codex-<版本>/ + 软链 $1）"
        update_codex_standalone "$1" "${BASH_REMATCH[1]}" "$3" || return 1
    else
        warn "认不出 codex 的安装方式：$1 -> $2"
        warn "它既不是当前 npm 的全局包，也不是「codex-<版本>/ 目录 + 软链」的布局，请按当初的安装方式手动更新"
        return 1
    fi
}

# update_codex_standalone <软链路径> <放各版本目录的上级目录> <当前版本>
update_codex_standalone() {
    local link="$1" root="$2" before="$3" suffix new_dir tarball vendor got

    npm_latest "$CODEX_PKG" || return 1
    if [ -n "$before" ] && version_ge "$before" "$LATEST"; then
        return 0
    fi
    EXPECTED="$LATEST"

    case "$(uname -m)" in
        x86_64)        suffix=linux-x64 ;;
        aarch64|arm64) suffix=linux-arm64 ;;
        *)             warn "不支持的 CPU 架构: $(uname -m)"; return 1 ;;
    esac

    new_dir="$root/codex-$LATEST"
    if [ -x "$new_dir/bin/codex" ]; then
        info "已存在 $new_dir，跳过下载"
    elif [ -e "$new_dir" ]; then
        warn "$new_dir 已存在但里面没有 bin/codex，删掉它之后重新执行"
        return 1
    else
        [ -w "$root" ] || { warn "$root 不可写，请用有权限的用户（或 sudo）重新执行"; return 1; }

        # 下载和解压都放在安装目录旁边，而不是 /tmp：包解开有 400 多 M，/ 盘小的机器放不下；
        # 同一块盘上最后的 mv 也只是改名，不会留下拷到一半的目录
        STAGE_DIR="$(mktemp -d "$root/.codex-update.XXXXXX")" || return 1
        info "下载 $CODEX_PKG@$LATEST-$suffix"
        npm pack "$CODEX_PKG@$LATEST-$suffix" --pack-destination "$STAGE_DIR" \
            >/dev/null 2>"$STAGE_DIR/npm.log" \
            || { tail -n 5 "$STAGE_DIR/npm.log" >&2; warn "下载失败"; return 1; }

        tarball="$(find "$STAGE_DIR" -maxdepth 1 -name '*.tgz' | head -n 1)"
        [ -n "$tarball" ] || { warn "npm pack 没有生成安装包"; return 1; }
        # --no-same-owner：root 解压时不沿用包内的 uid
        tar -xzf "$tarball" -C "$STAGE_DIR" --no-same-owner || return 1

        # 平台包里是 package/vendor/<目标平台>/{bin,codex-path,codex-resources}，目标平台目录只有一个
        vendor="$(find "$STAGE_DIR/package/vendor" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -n 1)"
        [ -n "$vendor" ] && [ -x "$vendor/bin/codex" ] \
            || { warn "安装包的目录结构和预期不一样（没有 vendor/<平台>/bin/codex），codex 可能改了打包方式"; return 1; }
        got="$(tool_version "$vendor/bin/codex" || true)"
        [ "$got" = "$LATEST" ] \
            || { warn "下载到的 codex 版本是 ${got:-未知}，不是 $LATEST"; return 1; }

        mv "$vendor" "$new_dir" || return 1
        rm -rf "$STAGE_DIR"
        STAGE_DIR=""
        info "已安装到 $new_dir"
    fi

    run_in "$(dirname "$link")" ln -sfn "$new_dir/bin/codex" "$link" || return 1
    info "软链 $link 已指向 $new_dir/bin/codex"
    info "旧版本目录没有动。回滚：把软链指回旧目录里的 codex；确认新版本没问题后可自行删除旧目录"
}

# ---------- 4. 执行 ----------
RESULTS=()
FAILED=0
record() { RESULTS+=("$(printf '%-8s %s' "$1" "$2")"); }

update_tool() {
    local name="$1" bin real before after running

    log "更新 $name"
    bin="$(command -v "$name" 2>/dev/null)" || {
        info "未安装，跳过"
        record "$name" "未安装，跳过"
        return 0
    }
    real="$(readlink -f "$bin")"
    before="$(tool_version "$bin" || true)"
    info "当前: ${before:-未知}（$real）"

    EXPECTED=""
    if ! "update_$name" "$bin" "$real" "$before"; then
        record "$name" "失败  仍是 ${before:-未知}"
        FAILED=1
        return 0
    fi

    hash -r
    after="$(tool_version "$bin" || true)"
    if [ -n "$EXPECTED" ] && [ "$after" != "$EXPECTED" ]; then
        # 包已经装好，但 PATH 里先找到的还是旧的那个
        warn "已安装 $EXPECTED，但 $bin 的版本仍是 ${after:-未知}，检查 PATH 里是否有另一份 $name"
        record "$name" "失败  $bin 仍是 ${after:-未知}，目标 $EXPECTED"
        FAILED=1
    elif [ "$after" = "$before" ]; then
        info "已是最新"
        record "$name" "已是最新  $after"
    else
        record "$name" "已更新    ${before:-未知} -> $after"
        running="$(pgrep -cx "$name" 2>/dev/null || true)"
        if [ "${running:-0}" -gt 0 ]; then
            info "有 $running 个 $name 进程正在运行，重启它们之后才用上新版本"
        fi
    fi
}

log "准备更新: ${TARGETS[*]}"
if [ -n "${https_proxy:-}${http_proxy:-}" ]; then
    info "使用代理: 是（来自 http_proxy / https_proxy）"
else
    info "使用代理: 否（直连）"
fi

for name in "${TARGETS[@]}"; do
    update_tool "$name"
done

# ---------- 5. 结果汇总 ----------
echo ""
echo "============================================================"
log "更新结果"
for line in "${RESULTS[@]}"; do
    info "$line"
done
echo "============================================================"

if [ "$FAILED" -ne 0 ]; then
    echo "有工具更新失败，检查上面的报错（多半是网络 / 代理问题），修复后重新执行本脚本即可。" >&2
    exit 1
fi
