# test-harness contract v1: see ~/Repos/tools/test-harness/README.md
#
# Every project answers to the same commands, so an LLM (or you) learns testing once:
#   just up-test      start a throwaway copy of the app (private network, no host ports)
#   just test         unit + integration tests (models mocked, CPU only)
#   just down-test    remove the throwaway copy and its volumes
#   just test-info    print test-harness.json
#
# Each test target ends with `th result`, which prints one `RESULT {json}` line.
# Lines marked EDIT are the per-project part; delete targets the project doesn't have
# (and remove them from "targets" in test-harness.json).

harness := env("TEST_HARNESS", home_directory() / "Repos/tools/test-harness")
th      := harness / "bin/th"
project := `python3 -c "import json; print(json.load(open('test-harness.json'))['project'])"`
run_id  := env("TH_RUN_ID", "manual")
run_dir := env("TH_RUN_DIR", "/mnt/scratch/temp/test-harness/" + project + "/" + run_id)
compose := "docker compose -f compose.test.yml -p " + project + "-test-" + run_id

export TH_RUN_DIR := run_dir

default:
    @just --list

test-info:
    @cat test-harness.json

up-test:
    {{th}} preflight > /dev/null
    mkdir -p {{run_dir}}/results {{run_dir}}/screens
    @docker image inspect ${ANIM_IMAGE:-anim-pipeline:local} > /dev/null 2>&1 || { echo "anim-pipeline:local is missing: a fresh build downloads ~3.7 GB of wheels, build it deliberately with docker compose build anim-pipeline"; exit 1; }
    {{compose}} up -d --wait

test:
    rm -rf {{run_dir}}/results/test && mkdir -p {{run_dir}}/results/test
    -{{compose}} exec -T app python -m pytest -q -p no:cacheprovider --junitxml=/results/test/junit.xml
    {{th}} result test {{run_dir}}/results/test

down-test:
    {{compose}} down -v --remove-orphans
