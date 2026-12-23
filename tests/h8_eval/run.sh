#!/usr/bin/env bash
# H-8 평가 재현. 저장소 루트에서 실행한다.
#   tests/h8_eval/run.sh mock                                  # 가짜 모델(무료). 실행 경로와 해시만 확인한다
#   H8_AWS_PROFILE=<프로필> tests/h8_eval/run.sh real           # 실제 Bedrock 호출(유료)
# 선택: H8_REV(평가할 커밋), H8_MAX_USD(비용 한도), H8_DB_PORT, H8_PYTHON
# 격리 DB는 임시 컨테이너로 만들고 끝나면 지운다. 결과는 git에서 제외되는 eval_data/private/h8/에 새 파일로 남긴다.
set -euo pipefail

mode=${1:-}
case "$mode" in mock | real) ;; *) echo "사용법: $0 mock|real" >&2; exit 2 ;; esac
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
rev=${H8_REV:-f8070fb} # 최초 평가에 쓴 커밋
port=${H8_DB_PORT:-55481}
python=${H8_PYTHON:-$repo/.venv/bin/python}
name=h8-eval-db-$$

if [ "$mode" = real ]; then
  profile=${H8_AWS_PROFILE:?"H8_AWS_PROFILE에 AWS 프로필 이름을 지정한다"}
  aws configure export-credentials --profile "$profile" --format process >/dev/null # 로그인이 유효한지 먼저 본다
fi

src=$(mktemp -d)
cleanup() {
  docker stop "$name" >/dev/null 2>&1 || true
  rm -r -- "$src"
}
trap cleanup EXIT
git -C "$repo" archive "$rev" | tar -x -C "$src"
mkdir -p "$src/tests/h8_eval" "$repo/eval_data/private/h8"
cp "$here"/h8_run.py "$here"/*.json "$src/tests/h8_eval/"

docker run -d --rm --name "$name" -e POSTGRES_DB=lms -e POSTGRES_USER=lms -e POSTGRES_PASSWORD=lms-ci \
  -p "127.0.0.1:$port:5432" pgvector/pgvector:pg17 >/dev/null
ready=
for _ in $(seq 60); do
  if docker exec "$name" pg_isready -h 127.0.0.1 -U lms -d lms >/dev/null 2>&1; then ready=1; break; fi
  sleep 0.5
done
[ -n "$ready" ] || { echo "격리 DB가 준비되지 않았다" >&2; exit 1; }

export PGHOST=127.0.0.1 PGPORT=$port PGDATABASE=lms PGUSER=lms PGPASSWORD=lms-ci
export PYTHONDONTWRITEBYTECODE=1 AWS_EC2_METADATA_DISABLED=true
H8_REVISION=$(git -C "$repo" rev-parse --short "$rev")
H8_OUT="$repo/eval_data/private/h8/$mode-$H8_REVISION-$(date -u +%Y%m%dT%H%M%SZ).json"
export H8_REVISION H8_OUT H8_TOKEN_RULE=off H8_MAX_USD=${H8_MAX_USD:-2}
unset H8_REAL
if [ "$mode" = real ]; then
  sonnet=bedrock/global.anthropic.claude-sonnet-4-6
  haiku=bedrock/global.anthropic.claude-haiku-4-5-20251001-v1:0
  # 임시 인증이 실행 중에 만료되지 않게 자동 갱신한다. ~/.aws는 고치지 않는다
  printf '[default]\nregion = ap-northeast-2\ncredential_process = env -u AWS_PROFILE AWS_CONFIG_FILE="%s" AWS_SHARED_CREDENTIALS_FILE="%s" aws configure export-credentials --profile "%s" --format process\n' \
    "${AWS_CONFIG_FILE:-$HOME/.aws/config}" "${AWS_SHARED_CREDENTIALS_FILE:-$HOME/.aws/credentials}" "$profile" >"$src/aws_config"
  unset AWS_PROFILE AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
  export AWS_CONFIG_FILE=$src/aws_config AWS_SHARED_CREDENTIALS_FILE=$src/no_credentials # 지정한 프로필만 쓴다
  export AWS_REGION=ap-northeast-2 AWS_REGION_NAME=ap-northeast-2 H8_REAL=1
  export H8_TUTOR=$sonnet H8_REWRITE=$sonnet H8_RERANK=$sonnet H8_JUDGE=$haiku
  export H8_PRICES="{\"$sonnet\":[0.003,0.015],\"$haiku\":[0.001,0.005]}" # 1천 토큰당 달러(입력, 출력)
fi

cd "$src"
"$python" -m pytest -q -p no:cacheprovider --show-capture=no tests/h8_eval/h8_run.py
echo "결과: $H8_OUT"
