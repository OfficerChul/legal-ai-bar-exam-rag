#!/bin/bash
# 최종 시스템 4단계를 처음부터 다시 돌린다.
#   필요: GPU(T4 이상, arctic-ko 임베딩), OPENROUTER_API_KEY(환경변수 또는 .env)
#   시간: 최초 1회 약 1.5~2시간 (BM25 형태소 분석 ~10분 + 문서 임베딩 ~30분 + 1~4단계 API ~1시간)
#   비용: OpenRouter 약 $1.7 (1단계 $0.85 / 2단계 $0.22 / 3단계 $0.11 / 4단계 $0.54)
# 끊기면 같은 명령으로 다시 실행: 끝난 단계는 건너뛰고, 단계 안에서도 끝난 문항은 다시 풀지 않는다.
# 같은 설정이어도 LLM 응답이 조금씩 달라 정확도가 ±2%p 안에서 흔들린다 (보고 수치는 results/final의 저장된 결과).
set -e
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8

# 변형 코퍼스로 돌리려면 먼저 python src/prepare.py <옵션>으로 만들고 CORPUS=<태그> ./run_final.sh (src/corpus.py)
S1=${CORPUS:+c-${CORPUS}_}bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln
OPTS="--retrievers bm25,arctic-ko --k 10 --k-option 4 --per-option --expand --select 12 --prompt aligned"

echo "=== 0) 데이터 준비 (최초 1회, 약 3분)"
[ -d data/legal-AI ] || git clone --depth 1 https://github.com/replicable/legal-AI data/legal-AI
[ -d data/statutes ] || { mkdir -p data/statutes && unzip -q -o data/legal-AI/statutes.zip -d data/statutes; }
[ -f data/processed/corpus.jsonl ] || python src/prepare.py
[ -z "$CORPUS" ] || [ -f "data/processed/corpus_${CORPUS}.jsonl" ] || { echo "data/processed/corpus_${CORPUS}.jsonl 없음 → python src/prepare.py <옵션>으로 먼저 만들 것"; exit 1; }

echo "=== 1단계: 지문별 하이브리드 검색 → Qwen 문서 선택 → 근거 정렬 풀이 (450문항)"
python src/run.py $OPTS

echo "=== 2단계: 원문 문서가 1단계 자료에 없던 문항만 참조조문 + 원문 1순위로 다시 풀기"
python src/run.py $OPTS --refs --source-first --route-from $S1

echo "=== 3단계: 근거가 약한 지문만 검증자가 다시 판정 (팩트체커)"
[ -f outputs/${S1}_refs_sf70_rt_fc.jsonl ] || python src/factcheck.py --from ${S1}_refs_sf70_rt

echo "=== 4단계: 추론이 가장 긴 30% 문항을 4번 더 풀어 5표 다수결"
[ -f outputs/${S1}_refs_sf70_rt_fc_vote4.jsonl ] || python src/revote.py --from ${S1}_refs_sf70_rt_fc

echo "=== 결과"
python src/report.py --dir outputs
