#!/usr/bin/env bash
# ============================================================
# 安装 Antigravity CLI（agy）并接入 OneAPI 网关
#
# 适用：Linux（在 Ubuntu x86_64 上实测），需要 curl。不需要 root。
# 幂等：可重复执行。agy 已装好就跳过安装，只刷新网关配置。
#
# 用法：
#   export AGY_LLM_GATEWAY_URL=https://oneapi.example.com   # 网关根地址，不带 /v1
#   export AGY_LLM_GATEWAY_API_KEY=sk-xxxx
#   bash setup_agy_oneapi.sh
#   bash setup_agy_oneapi.sh -h
#
# 做了什么：
#   1. 用官方安装脚本把 agy 装到 $INSTALL_DIR/antigravity-cli/bin
#      （官方脚本会校验 SHA512，并自己往 ~/.zshrc、~/.bashrc 里加 PATH）
#   2. 没指定模型列表时，从网关的 /v1/models 取全部模型
#   3. 把网关地址、key、协议、模型列表写进 ~/.config/antigravity/gateway.env（权限 600）
#   4. 在已有的 ~/.zshrc、~/.bashrc 末尾各加一段加载这个文件的代码，改之前自动备份。
#      key 只存在于 gateway.env，不进 rc 文件，也不进本仓库
#   5. 用默认模型实际发一次请求，确认整条链路可用
#
# 必填环境变量：
#   AGY_LLM_GATEWAY_URL             网关根地址
#   AGY_LLM_GATEWAY_API_KEY         网关签发的 key
#
# 可选环境变量：
#   AGY_LLM_GATEWAY_MODELS          逗号分隔的模型列表，第一个是默认模型。
#                                   不设置时取网关 /v1/models 的全部模型，按名称排序
#   AGY_LLM_GATEWAY_WIRE_PROTOCOL   openai（默认，走 /v1/chat/completions）或
#                                   genai（走 Gemini 原生接口，网关上要有 Gemini 模型）
#   AGY_GATEWAY_DIRECT              1（默认）把网关域名加入 no_proxy，开着代理也直连网关；
#                                   网关本身要经代理才能访问时设为 0
#   INSTALL_DIR                     agy 安装目录的上级，默认 ~/opt/external（二进制约 350M）
#   http_proxy / https_proxy        下载 agy 时使用。设置了就用，不设置就直连
#
# 踩坑记录（agy 1.5.31）：
#   - 不要用 modelProvider=gemini + GEMINI_API_KEY 的方式接 OneAPI：那种方式用
#     x-goog-api-key 头传 key，OneAPI 只认 Authorization: Bearer，会报 401「未提供令牌」。
#     这里用的是 Enterprise Gateway 模式（AGY_LLM_GATEWAY_*），key 以 Bearer 方式发送。
#   - 网关配置只有环境变量生效。写进 ~/.antigravity/settings.json 或
#     ~/.gemini/antigravity-cli/settings.json 的 gateway 段，CLI 不读，照样要求登录 Google。
#   - openai 协议下必须给出模型列表，否则 agy 会去请求网关上不存在的 Gemini 模型名。
#   - 非 Gemini 模型会被 agy 当成「未识别的模型家族」，单次输出限制在 4096 token，
#     长文件写入可能被截断。日志提示的解法是在 /etc/antigravity/admin_settings.json 的
#     models.list[] 里给模型设置 maxOutputTokens；本脚本没有做这一步。
# ============================================================
set -euo pipefail

# ---------- 0. 配置 ----------
INSTALLER_URL="https://antigravity.google/cli/install.sh"
INSTALL_DIR="${INSTALL_DIR:-$HOME/opt/external}"
AGY_BIN_DIR="$INSTALL_DIR/antigravity-cli/bin"
ENV_FILE="$HOME/.config/antigravity/gateway.env"

GATEWAY_URL="${AGY_LLM_GATEWAY_URL:-}"
GATEWAY_KEY="${AGY_LLM_GATEWAY_API_KEY:-}"
PROTOCOL="${AGY_LLM_GATEWAY_WIRE_PROTOCOL:-openai}"
MODELS="${AGY_LLM_GATEWAY_MODELS:-}"
DIRECT="${AGY_GATEWAY_DIRECT:-1}"

# rc 文件里的标记，靠它判断是否已经加过，避免重复追加
RC_BEGIN="# >>> antigravity-cli oneapi gateway >>>"
RC_END="# <<< antigravity-cli oneapi gateway <<<"

log()  { echo "==> $*"; }
info() { echo "    $*"; }
warn() { echo "    [警告] $*" >&2; }
die()  { echo "错误: $*" >&2; exit 1; }

usage() {
    # 直接打印文件头部的注释块
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

# ---------- 1. 解析参数、检查输入 ----------
for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        *)         die "不认识的参数: $arg（用 -h 查看用法）" ;;
    esac
done

command -v curl >/dev/null 2>&1 || die "未找到 curl，请先安装"

[ -n "$GATEWAY_URL" ] || die "请先 export AGY_LLM_GATEWAY_URL=<网关根地址>"
[ -n "$GATEWAY_KEY" ] || die "请先 export AGY_LLM_GATEWAY_API_KEY=<网关 key>"

GATEWAY_URL="${GATEWAY_URL%/}"
case "$GATEWAY_URL" in
    http://*|https://*) ;;
    *) die "AGY_LLM_GATEWAY_URL 要以 http:// 或 https:// 开头: $GATEWAY_URL" ;;
esac
case "$GATEWAY_URL" in
    */v1|*/v1beta) die "AGY_LLM_GATEWAY_URL 填网关根地址，不要带 /v1: $GATEWAY_URL" ;;
esac
case "$PROTOCOL" in
    openai|genai) ;;
    *) die "AGY_LLM_GATEWAY_WIRE_PROTOCOL 只能是 openai 或 genai: $PROTOCOL" ;;
esac
case "$DIRECT" in
    0|1) ;;
    *) die "AGY_GATEWAY_DIRECT 只能是 0 或 1: $DIRECT" ;;
esac

# 这些值会原样放进 gateway.env 的单引号里，含单引号或换行会把文件写坏
check_quotable() {
    case "$2" in
        *"'"*|*$'\n'*) die "$1 里不能有单引号或换行" ;;
    esac
}
check_quotable "AGY_LLM_GATEWAY_URL" "$GATEWAY_URL"
check_quotable "AGY_LLM_GATEWAY_API_KEY" "$GATEWAY_KEY"
check_quotable "AGY_LLM_GATEWAY_MODELS" "$MODELS"

# 从地址里取出域名：去掉协议、路径、端口。域名会写进 gateway.env 的 no_proxy 语句，只放行常规字符
GATEWAY_HOST="${GATEWAY_URL#*://}"
GATEWAY_HOST="${GATEWAY_HOST%%/*}"
GATEWAY_HOST="${GATEWAY_HOST%%:*}"
case "$GATEWAY_HOST" in
    ""|*[!A-Za-z0-9._-]*) die "无法从 AGY_LLM_GATEWAY_URL 里取出合法的域名: $GATEWAY_URL" ;;
esac

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

# ---------- 2. 安装 agy ----------
agy_ok() { [ -x "$1" ] && "$1" --version >/dev/null 2>&1; }

install_agy() {
    log "安装 Antigravity CLI"

    # PATH 里已经有能用的 agy（比如装在官方默认的 ~/.local/bin）就直接复用
    if command -v agy >/dev/null 2>&1 && agy_ok "$(command -v agy)"; then
        AGY_BIN="$(command -v agy)"
    elif agy_ok "$AGY_BIN_DIR/agy"; then
        AGY_BIN="$AGY_BIN_DIR/agy"
    else
        AGY_BIN=""
    fi
    if [ -n "$AGY_BIN" ]; then
        info "已安装: $AGY_BIN（$("$AGY_BIN" --version | head -n 1)），跳过"
        return 0
    fi

    if [ -n "${https_proxy:-}${http_proxy:-}" ]; then
        info "使用代理: 是（来自 http_proxy / https_proxy）"
    else
        info "使用代理: 否（直连）"
    fi

    curl -fsSL "$INSTALLER_URL" -o "$TMP_DIR/install.sh" \
        || die "下载官方安装脚本失败: $INSTALLER_URL（检查网络 / 代理）"
    bash "$TMP_DIR/install.sh" --dir "$AGY_BIN_DIR"

    AGY_BIN="$AGY_BIN_DIR/agy"
    agy_ok "$AGY_BIN" || die "安装后 $AGY_BIN 仍不可用。如果该文件已存在但损坏，删掉后重新执行本脚本"
    info "已安装到 $AGY_BIN（$("$AGY_BIN" --version | head -n 1)）"
}

# ---------- 3. 模型列表 ----------
discover_models() {
    local body noproxy=()

    if [ "$DIRECT" = 1 ]; then
        noproxy=(--noproxy "$GATEWAY_HOST")
    fi

    # key 经 stdin 交给 curl，不出现在命令行参数里，ps 看不到
    body="$(printf 'header = "Authorization: Bearer %s"\n' "$GATEWAY_KEY" \
        | curl -fsS --max-time 30 ${noproxy[@]+"${noproxy[@]}"} -K - "$GATEWAY_URL/v1/models")" || return 1

    # 不依赖 jq / python：直接抠出每个 "id" 的值。modelperm- 开头的是权限对象的 id，不是模型
    printf '%s' "$body" \
        | grep -o '"id"[[:space:]]*:[[:space:]]*"[^"]*"' \
        | sed -E 's/^"id"[[:space:]]*:[[:space:]]*"//; s/"$//' \
        | grep -v '^modelperm-' \
        | LC_ALL=C sort -u \
        | paste -sd, -
}

resolve_models() {
    log "确定模型列表"

    if [ -n "$MODELS" ]; then
        info "使用 AGY_LLM_GATEWAY_MODELS 指定的列表"
    elif [ "$PROTOCOL" = genai ]; then
        info "genai 协议且未指定模型，沿用 agy 内置的 Gemini 模型列表"
        return 0
    else
        MODELS="$(discover_models)" \
            || die "从 $GATEWAY_URL/v1/models 获取模型列表失败。检查地址和 key，或直接用 AGY_LLM_GATEWAY_MODELS 指定"
        [ -n "$MODELS" ] || die "网关的 /v1/models 没有返回任何模型，请用 AGY_LLM_GATEWAY_MODELS 指定"
        check_quotable "网关返回的模型名" "$MODELS"
        info "从网关 /v1/models 取到全部模型"
    fi

    DEFAULT_MODEL="${MODELS%%,*}"
    info "默认模型: $DEFAULT_MODEL"
    info "全部模型: $MODELS"
}

# ---------- 4. 写配置 ----------
write_env_file() {
    log "写入网关配置"
    mkdir -p "$(dirname "$ENV_FILE")"

    # 先写临时文件再改名：既保证文件从创建起就是 600，也避免写到一半被别的 shell 加载
    (
        umask 077
        {
            echo "# Antigravity CLI（agy）-> OneAPI 网关。由 setup_agy_oneapi.sh 生成，被 ~/.zshrc、~/.bashrc 加载。"
            echo "# agy 把 key 以 Authorization: Bearer 的方式发给网关。"
            echo "export AGY_LLM_GATEWAY_URL='$GATEWAY_URL'"
            echo "export AGY_LLM_GATEWAY_API_KEY='$GATEWAY_KEY'"
            echo "export AGY_LLM_GATEWAY_WIRE_PROTOCOL='$PROTOCOL'"
            if [ -n "$MODELS" ]; then
                echo "# /model 和 --model 可选的模型，第一个是默认模型。"
                echo "export AGY_LLM_GATEWAY_MODELS='$MODELS'"
            fi
            if [ "$DIRECT" = 1 ]; then
                echo "# 即使设置了 http_proxy / https_proxy，也直连网关。"
                echo "case \",\${no_proxy:-},\" in *\",$GATEWAY_HOST,\"*) ;; *) export no_proxy=\"\${no_proxy:+\$no_proxy,}$GATEWAY_HOST\" ;; esac"
                echo "case \",\${NO_PROXY:-},\" in *\",$GATEWAY_HOST,\"*) ;; *) export NO_PROXY=\"\${NO_PROXY:+\$NO_PROXY,}$GATEWAY_HOST\" ;; esac"
            fi
        } > "$ENV_FILE.tmp"
    )
    mv -f "$ENV_FILE.tmp" "$ENV_FILE"
    info "已写入 $ENV_FILE（权限 600）"
}

# 在 rc 文件末尾追加加载 gateway.env 的代码块
hook_rc() {
    local rc="$1" backup

    if grep -qF "$RC_BEGIN" "$rc"; then
        info "$rc 已加载 gateway.env，跳过"
        return 0
    fi

    backup="$rc.bak.$(date +%Y%m%d_%H%M%S)"
    cp -p "$rc" "$backup"
    {
        echo ""
        echo "$RC_BEGIN"
        echo "# agy 的网关地址、key、模型列表放在权限 600 的文件里，不写在这里。"
        # 写成字面量 \$HOME，由登录的 shell 自己展开
        echo "[ -r \"\$HOME/.config/antigravity/gateway.env\" ] && . \"\$HOME/.config/antigravity/gateway.env\""
        echo "$RC_END"
    } >> "$rc"
    info "已在 $rc 末尾加入加载代码，改动前的版本备份在 $backup"
}

hook_rc_files() {
    local rc hooked=0

    log "让 shell 启动时加载网关配置"
    for rc in "$HOME/.zshrc" "$HOME/.bashrc"; do
        if [ -f "$rc" ]; then
            hook_rc "$rc"
            hooked=1
        fi
    done
    if [ "$hooked" -eq 0 ]; then
        warn "没有找到 ~/.zshrc 或 ~/.bashrc，请自行在 shell 启动文件里加上: . \"$ENV_FILE\""
    fi
}

# ---------- 5. 验证 ----------
verify() {
    local args=(-p "Reply with exactly: pong" --print-timeout 120s) reply

    log "验证：用默认模型发一次请求"
    if [ -n "${DEFAULT_MODEL:-}" ]; then
        args+=(--model "$DEFAULT_MODEL")
    fi

    # 在子 shell 里加载刚写好的配置，和新开一个终端时的效果一致；
    # 切到临时目录，避免 agy 把当前目录当成项目记下来
    reply="$(
        # shellcheck disable=SC1090
        . "$ENV_FILE"
        cd "$TMP_DIR"
        if command -v timeout >/dev/null 2>&1; then
            timeout 150 "$AGY_BIN" "${args[@]}" 2>&1
        else
            "$AGY_BIN" "${args[@]}" 2>&1
        fi
    )" || { printf '%s\n' "$reply" | tail -n 5 >&2; return 1; }

    # 个别模型偶尔会以退出码 0 返回空内容，这也算失败
    [ -n "$reply" ] || { warn "模型返回了空内容"; return 1; }
    info "模型回复: $(printf '%s' "$reply" | tail -n 1)"
}

# ---------- 6. 执行 ----------
install_agy
resolve_models
write_env_file
hook_rc_files

echo ""
echo "============================================================"
if ! verify; then
    echo "配置已写入，但验证请求失败。常见原因：key 无效（401）、默认模型在网关上没有可用渠道（503）、" >&2
    echo "开着代理却连不上网关。修复后重新执行本脚本即可。" >&2
    exit 1
fi

echo ""
log "完成"
info "agy:      $AGY_BIN"
info "网关配置: $ENV_FILE"
echo ""
echo "下一步："
echo "  新开一个终端，或执行 source ~/.zshrc（bash 用 source ~/.bashrc）"
echo "  agy                        # 进入交互界面"
if [ -n "${DEFAULT_MODEL:-}" ]; then
    echo "  agy --model \"<模型名>\"     # 换模型；会话内用 /model 切换"
fi
echo "============================================================"
