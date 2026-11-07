#!/bin/bash
# 로그인 노드(onprem-slurm-login01)에서 실행. 검색/리랭킹(GPU)만 돌려 runs/*.dryrun.jsonl 을 만든다.
#   RUN="--embedder arctic_ko --reranker qwen8b --candidates 20" SHARDS=4 bash slurm/submit_aaai.sh   # GPU 4장에 450문항 분할
#   BUILD=qwen3emb4b bash slurm/submit_aaai.sh                                                     # 색인 빌드
#   API=1 RUN="..." bash slurm/submit_aaai.sh   # compute 노드에 인터넷이 되면 API 호출까지 한 잡에서 (--dry-run 없이)
#   DRY=1 → sbatch 커맨드만 출력
# compute 노드 인터넷 불필요: HF 오프라인 캐시($P/.cache/huggingface) + 사전 설치 패키지($P/pylib) 사용.
# 끝나면 API 단계(인터넷 되는 곳):  python suhee_rag.py run <같은 RUN 옵션> --from-dryrun "runs/<name>_2024_2025_2026*.dryrun.jsonl" --workers 32
set -u
P=/nfsdata/home/suhee.yoon/legal_rag
W=$P/legal-ai-bar-exam-rag
LOG=$W/logs/slurm; mkdir -p "$LOG"
SB="--partition=dilab-aaai --account=dilab-aaai --qos=qos-di-aaai-top"
ENV="export HF_HOME=$P/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$P/pylib:\${PYTHONPATH:-}"
submit() {  # $1=name $2=cmd
  echo "sbatch $SB --gres=gpu:1 --cpus-per-task=${CPUS:-8} --mem=${MEM:-120G} --time=${TIME:-12:00:00} --job-name=$1"
  echo "  --wrap=\"$2\""
  [ "${DRY:-0}" = 1 ] && return
  sbatch $SB --gres=gpu:1 --cpus-per-task=${CPUS:-8} --mem=${MEM:-120G} --time=${TIME:-12:00:00} --job-name="$1" \
    --container-image=/lab-di/docker_img/suhee.yoon/medmcqa-env+latest.sqsh \
    --container-mounts=/lab-di:/lab-di,/nfsdata:/nfsdata --container-workdir=$W \
    --output=$LOG/%j_%x.log --error=$LOG/%j_%x.log --wrap="$2"
}
if [ -n "${BUILD:-}" ]; then
  submit "build_$BUILD" "$ENV; /opt/venv/bin/python -u suhee_rag.py build --embedder $BUILD"
  exit 0
fi
: "${RUN:?RUN=\"--embedder ... \" 필요}"
NAME="rag_$(echo "$RUN" | tr -d ' -' | cut -c1-30)"
N=${SHARDS:-1}
for ((k=0; k<N; k++)); do
  SH=""; [ "$N" -gt 1 ] && SH="--shard $k/$N"
  if [ "${API:-0}" = 1 ]; then
    submit "${NAME}_s$k" "$ENV; /opt/venv/bin/python -u suhee_rag.py run $RUN $SH --workers ${WORKERS:-32}"
  else
    submit "${NAME}_s$k" "$ENV; /opt/venv/bin/python -u suhee_rag.py run $RUN $SH --dry-run"
  fi
done
