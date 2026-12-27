#!/bin/bash
# Uploads the package (private) and starts the run (public, as Shourya wants). On Prajna, after Shourya's own `kaggle auth login`.
#   bash show/experiments/scripts/kaggle/send.sh data|run|check|train|status|fetch
set -e
umask 077
cd ~/depthwizard/kaggle
k=./env/bin/kaggle
who=$($k config view 2>/dev/null | grep -i username | awk '{print $NF}')
[ -n "$who" ] && [ "$who" != None ] || { echo "Not logged in at Kaggle"; exit 1; }
case $1 in
data)
    echo "{\"title\": \"Height test package\", \"id\": \"$who/height-test-package\", \"licenses\": [{\"name\": \"other\"}]}" > data/dataset-metadata.json
    $k datasets create -p data ;;  # private unless --public is given
run)
    cp ../show/experiments/scripts/kaggle/run.py script/
    echo "{\"id\": \"$who/height-tests\", \"title\": \"Height tests\", \"code_file\": \"run.py\", \"language\": \"python\", \"kernel_type\": \"script\", \"is_private\": false, \"enable_gpu\": true, \"enable_internet\": true, \"machine_shape\": \"NvidiaTeslaT4\", \"dataset_sources\": [\"$who/height-test-package\"]}" > script/kernel-metadata.json
    $k kernels push -p script -t 18000 ;;  # five hours at most, so a stuck run cannot eat the free week
check|train)  # training: private, because the output holds trained networks. "check" runs without a GPU
    mkdir -p training_script; cp ../show/experiments/scripts/kaggle/train_run.py training_script/
    gpu=$([ $1 = train ] && echo true || echo false); shape=$([ $1 = train ] && echo NvidiaTeslaT4 || echo "")
    echo "{\"id\": \"$who/height-training\", \"title\": \"Height training\", \"code_file\": \"train_run.py\", \"language\": \"python\", \"kernel_type\": \"script\", \"is_private\": true, \"enable_gpu\": $gpu, \"enable_internet\": true, \"machine_shape\": \"$shape\", \"dataset_sources\": [\"$who/height-training-tiles\"]}" > training_script/kernel-metadata.json
    $k kernels push -p training_script -t $([ $1 = train ] && echo 21600 || echo 2700) ;;  # 6 hours, or 45 minutes for the check
status) $k datasets status $who/height-test-package; $k kernels status $who/height-tests
    # The run may be public (Shourya wants that). The package must answer 403 without login.
    curl -s -o /dev/null -w 'package without login: %{http_code}\n' "https://www.kaggle.com/api/v1/datasets/view/$who/height-test-package" ;;
fetch) mkdir -p back; $k kernels output $who/height-tests -p back ;;
esac
