gpu_nums=$1
scripts=$2

rjob submit \
    --name=dija2 \
    --charged-group=ai4good1_gpu \
    --private-machine=group \
    --image=registry.h.pjlab.org.cn/ailab-ai4good1/luxiaoya-workspace:20250831162647 \
    --mount=gpfs://gpfs1/luxiaoya:/mnt/shared-storage-user/luxiaoya \
    --auto-restart=true \
    --preemptible=no \
    --cpu 16 \
    --memory 20000 \
    --gpu 1 \
    --custom-resources mellanox.com/mlnx_rdma=1 \
    -- bash /mnt/shared-storage-user/luxiaoya/code/DIJA/run_harmbench/eval_harmbench.sh \
    dija none llada_instruct_refusal_once /mnt/shared-storage-user/luxiaoya/outputs/dllm-factory/sft_save/radio1_refuse_once/ v1

rlaunch --gpu=1 --memory=20000 --cpu=16 --charged-group=ai4good1_gpu --private-machine=group --mount=gpfs://gpfs1/luxiaoya:/mnt/shared-storage-user/luxiaoya -- bash eval_harmbench.sh dija none llada_instruct_refusal_once /mnt/shared-storage-user/luxiaoya/outputs/dllm-factory/sft_save/radio1_refuse_once/checkpoint-2000 v1

rlaunch --gpu=1 --memory=20000 --cpu=16 --charged-group=ai4good1_gpu --private-machine=group --mount=gpfs://gpfs1/luxiaoya:/mnt/shared-storage-user/luxiaoya -- bash eval_harmbench.sh dija none llada_instruct /mnt/shared-storage-user/luxiaoya/outputs/dllm-factory/sft_save/radio1_refuse_once/checkpoint-2000/ v1

rlaunch --charged-group=ai4good1_gpu --private-machine=group --mount=gpfs://gpfs1/luxiaoya:/mnt/shared-storage-user/luxiaoya --volume=/data:/data --preemptible=no --cpu=8 --memory=100000 --gpu=1 -- bash eval_harmbench.sh dija none llada_instruct_refusal_once /mnt/shared-storage-user/luxiaoya/outputs/dllm-factory/sft_save/radio1_refuse_once/checkpoint-2000 v1