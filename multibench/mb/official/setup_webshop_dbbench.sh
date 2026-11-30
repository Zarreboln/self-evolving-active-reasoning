#!/bin/bash
# One-off setup for the WebShop and DBBench adapters on ORCD (no root, no docker).
#
# Both benches are taken from AgentBench's function-calling release (THUDM/AgentBench, commit
# d1e4a10, "agentbench_fc"), the version Harness-R1 (arXiv 2608.02276) runs: WebShop with its full
# product set and human goals, DBBench on MySQL 8 with execute_sql / commit_final_answer.
#
#   env      a python 3.10 env with WebShop's own dependencies (the WebShop server runs in it;
#            the mb adapters only talk to it over a local socket)
#   webshop  princeton-nlp/WebShop at the commit AgentBench pins, AgentBench's patch applied, the
#            full product files, the Lucene index (single-threaded, as AgentBench builds it)
#   dbbench  AgentBench's dbbench data files, a MySQL 8 apptainer image, mysql-connector-python for
#            the mb venv (installed with --target into a side dir; the mbench venv is not touched)
#
#   bash mb/official/setup_webshop_dbbench.sh env|webshop_code|webshop_data|webshop_index|dbbench
# Everything goes to $P/mbench_data and $P/envs (the pool: no file-count quota), never to $HOME.
set -euo pipefail
P=${MB_POOL:-$HOME/orcd/pool/ar_harness}
E=$P/envs; D=$P/mbench_data; W=$D/webshop/WebShop
AB_COMMIT=d1e4a10db08c87075c78972e48ecc182be03e2d5
WS_COMMIT=64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd
AB_RAW=https://raw.githubusercontent.com/THUDM/AgentBench/$AB_COMMIT
MYSQL_TAG=8.4.7
export JAVA_HOME=${JAVA_HOME:-$HOME/mb_support/opt/jdk17}
export PATH=$JAVA_HOME/bin:$PATH
mkdir -p $E $D/webshop $D/dbbench

case "${1:-}" in
env)
  source /orcd/software/core/001/pkg/miniforge/26.7.2-0/etc/profile.d/conda.sh
  [ -x $E/webshop/bin/python ] || conda create -y -q -p $E/webshop python=3.10
  # AgentBench's requirements.txt for webshop (pyserini 0.17, transformers 4.19.2, CPU torch, ...);
  # torch is newer than AgentBench's 1.11 (no py3.10 wheels of that on this cluster's index) and is
  # only imported, never used, in text mode. pyserini goes in --no-deps: its nmslib / lightgbm
  # extras do not build on py3.10 and only its dense retrievers use them. The resulting versions
  # are in mb/official/webshop_env_freeze.txt.
  $E/webshop/bin/pip install -q "beautifulsoup4~=4.11" "cleantext~=1.1" "Flask~=2.1.2" "gym~=0.24.0" \
      "numpy<2.0" "rank_bm25~=0.2.2" "requests~=2.27" "rich~=12.4" "selenium~=4.2" "spacy~=3.3" \
      "blis<=1.2.0" "thefuzz~=0.19.0" tqdm "Werkzeug<3.0" gdown pyjnius pandas faiss-cpu \
      "transformers==4.19.2" sentencepiece scikit-learn onnxruntime 2>&1 | tail -3
  $E/webshop/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu "torch==2.5.1"
  $E/webshop/bin/pip install -q --no-deps "pyserini==0.17.0"
  $E/webshop/bin/python -m spacy download en_core_web_lg
  $E/webshop/bin/python -m spacy download en_core_web_sm
  # the mb venv's MySQL client, kept out of the mbench venv itself
  $E/mbench/bin/pip install -q --target $E/mb_extra "mysql-connector-python==9.1.0"
  ;;
webshop_code)
  if [ ! -d $W/.git ]; then git clone -q https://github.com/princeton-nlp/WebShop.git $W; fi
  cd $W && git checkout -q $WS_COMMIT
  if ! grep -q en_core_web_lg web_agent_site/engine/goal.py; then
    curl -sfL $AB_RAW/src/server/tasks/webshop/webshop.patch -o /tmp/ab_webshop_$$.patch
    git apply /tmp/ab_webshop_$$.patch && rm /tmp/ab_webshop_$$.patch
  fi
  ;;
webshop_data)
  # The three files AgentBench's Dockerfile downloads with gdown (WebShop's setup.sh ids for the
  # full set). Those Google Drive ids return 404 as of 2026-11-29, so they come from a Hugging Face
  # mirror at a pinned revision; four independent mirrors (YWZBrandon/webshop-data,
  # HongbangYuan/webshop, Yuxuan13/webshop_dataset, quanwei0/webshop-minimal) carry byte-identical
  # sizes and LFS hashes. The sha256 sums are checked below.
  mkdir -p $W/data && cd $W/data
  HF=https://huggingface.co/datasets/YWZBrandon/webshop-data/resolve/ce990fff5aee388db2706f07820c578ab68e0453
  for f in items_human_ins.json items_ins_v2.json items_shuffle.json; do
    if [ ! -s $f ]; then curl -sfL --retry 5 -o $f.part $HF/$f && mv $f.part $f; fi
  done
  sha256sum -c <<'SUMS'
cf78667548a71786e1d9049c24b802e48e1084ad4bb021cae56ce1f6d96954a3  items_human_ins.json
1d36af476bdb8f82a5da62bd8acdabe54cd8de2fa84010d37da5c4890feb447e  items_ins_v2.json
2ef591d65df3af89e972ab72468eb82cbf124d876552d9f3678667edd620a6c8  items_shuffle.json
SUMS
  ls -la
  ;;
webshop_index)
  cd $W/search_engine && mkdir -p resources indexes
  [ -s resources/documents.jsonl ] || $E/webshop/bin/python convert_product_file_format.py
  PATH=$E/webshop/bin:$PATH bash run_indexing.sh
  ;;
dbbench)
  cd $D/dbbench
  for f in standard.jsonl dev.jsonl db_out_new.jsonl; do
    [ -s $f ] || curl -sfL $AB_RAW/data/dbbench/$f -o $f
  done
  # apptainer caches layers under ~/.apptainer by default: keep them in the pool (home has a file quota)
  export APPTAINER_CACHEDIR=$P/apptainer_cache APPTAINER_TMPDIR=/tmp/$USER/apptainer_tmp  # unpacking needs a local disk (NFS refuses xattrs)
  mkdir -p $APPTAINER_CACHEDIR $APPTAINER_TMPDIR
  command -v apptainer >/dev/null || { set +eu; source /etc/profile >/dev/null 2>&1; module load apptainer; set -eu; }
  [ -s mysql_$MYSQL_TAG.sif ] || apptainer -q pull mysql_$MYSQL_TAG.sif docker://mysql:$MYSQL_TAG
  wc -l *.jsonl; ls -la
  ;;
*) echo "usage: $0 env|webshop_code|webshop_data|webshop_index|dbbench"; exit 2;;
esac
