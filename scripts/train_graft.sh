#!/usr/bin/env bash
# GRAFT training launcher.
set -euo pipefail

require_var() {
    local name="$1"
    if [[ -z "${!name:-}" ]]; then
        printf 'Missing required environment variable: %s\n' "$name" >&2
        exit 2
    fi
}

required_variables=(
    PYTHON_BIN
    VERL_CONFIG_LAYOUT
    MODEL_PATH
    TRAIN_FILE
    VALIDATION_FILE
    OUTPUT_DIR
    RUN_NAME
    PROJECT_NAME
    NUM_GPUS
    NUM_NODES
    TRAIN_BATCH_SIZE
    VALIDATION_BATCH_SIZE
    MINI_BATCH_SIZE
    ROLLOUT_SAMPLES
    MAX_PROMPT_LENGTH
    MAX_RESPONSE_LENGTH
    LEARNING_RATE
    WEIGHT_DECAY
    LEARNING_RATE_WARMUP_RATIO
    TOTAL_EPOCHS
    TOTAL_TRAINING_STEPS
    SAVE_FREQUENCY
    TEST_FREQUENCY
    ROLLOUT_BACKEND
    ROLLOUT_MODE
    ROLLOUT_DTYPE
    ROLLOUT_LOAD_FORMAT
    ROLLOUT_TEMPERATURE
    ROLLOUT_TOP_K
    ROLLOUT_TOP_P
    ROLLOUT_IGNORE_EOS
    ROLLOUT_DISABLE_LOG_STATS
    ROLLOUT_MAX_MODEL_LEN
    TENSOR_PARALLEL_SIZE
    GPU_MEMORY_UTILIZATION
    MAX_BATCHED_TOKENS
    MAX_NUM_SEQS
    MAX_TOKEN_LENGTH_PER_GPU
    NORMALIZE_GRPO_ADVANTAGE
    USE_KL_IN_REWARD
    REWARD_KL_COEFFICIENT
    USE_KL_LOSS
    KL_LOSS_COEFFICIENT
    KL_LOSS_TYPE
    ENTROPY_COEFFICIENT
    GRADIENT_CLIP_NORM
    LOSS_AGGREGATION_MODE
    USE_DYNAMIC_BATCH_SIZE
    PARAMETER_OFFLOAD
    OPTIMIZER_OFFLOAD
    ACTIVATION_OFFLOAD
    GRADIENT_CHECKPOINTING
    REMOVE_PADDING
    FREE_CACHE_ENGINE
    LAYERED_SUMMON
    CHUNKED_PREFILL
    ENFORCE_EAGER
    SHUFFLE_TRAINING_DATA
    TRUST_REMOTE_CODE
    VALIDATE_BEFORE_TRAINING
    CRITIC_WARMUP_STEPS
    RESUME_MODE
    LOGGER_BACKENDS
    LORA_RANK
    LORA_ALPHA
    LORA_TARGET_MODULES
)

for variable_name in "${required_variables[@]}"; do
    require_var "$variable_name"
done

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repository_root="$(cd "$script_dir/.." && pwd)"
reward_file="$repository_root/src/graft/grpo/reward.py"

if [[ ! -f "$reward_file" ]]; then
    printf 'Reward module not found: %s\n' "$reward_file" >&2
    exit 2
fi

case "$VERL_CONFIG_LAYOUT" in
    current)
        verl_compatibility_args=(
            "actor_rollout_ref.actor.optim.clip_grad=$GRADIENT_CLIP_NORM"
            "reward.reward_model.enable=false"
            "reward.reward_manager.name=naive"
            "reward.custom_reward_function.path=$reward_file"
            "reward.custom_reward_function.name=compute_score"
        )
        ;;
    *)
        printf 'VERL_CONFIG_LAYOUT must be current\n' >&2
        exit 2
        ;;
esac

"$PYTHON_BIN" -m verl.trainer.main_ppo \
    "${verl_compatibility_args[@]}" \
    trainer.experiment_name="$RUN_NAME" \
    trainer.project_name="$PROJECT_NAME" \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$VALIDATION_FILE" \
    data.train_batch_size="$TRAIN_BATCH_SIZE" \
    data.val_batch_size="$VALIDATION_BATCH_SIZE" \
    data.max_prompt_length="$MAX_PROMPT_LENGTH" \
    data.max_response_length="$MAX_RESPONSE_LENGTH" \
    data.shuffle="$SHUFFLE_TRAINING_DATA" \
    data.trust_remote_code="$TRUST_REMOTE_CODE" \
    data.reward_fn_key=data_source \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo="$NORMALIZE_GRPO_ADVANTAGE" \
    algorithm.use_kl_in_reward="$USE_KL_IN_REWARD" \
    algorithm.kl_ctrl.kl_coef="$REWARD_KL_COEFFICIENT" \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.lora_rank="$LORA_RANK" \
    actor_rollout_ref.model.lora_alpha="$LORA_ALPHA" \
    actor_rollout_ref.model.target_modules="$LORA_TARGET_MODULES" \
    actor_rollout_ref.model.enable_gradient_checkpointing="$GRADIENT_CHECKPOINTING" \
    actor_rollout_ref.model.enable_activation_offload="$ACTIVATION_OFFLOAD" \
    actor_rollout_ref.model.use_remove_padding="$REMOVE_PADDING" \
    actor_rollout_ref.actor.use_kl_loss="$USE_KL_LOSS" \
    actor_rollout_ref.actor.kl_loss_coef="$KL_LOSS_COEFFICIENT" \
    actor_rollout_ref.actor.kl_loss_type="$KL_LOSS_TYPE" \
    actor_rollout_ref.actor.entropy_coeff="$ENTROPY_COEFFICIENT" \
    actor_rollout_ref.actor.ppo_mini_batch_size="$MINI_BATCH_SIZE" \
    actor_rollout_ref.actor.optim.lr="$LEARNING_RATE" \
    actor_rollout_ref.actor.optim.weight_decay="$WEIGHT_DECAY" \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio="$LEARNING_RATE_WARMUP_RATIO" \
    actor_rollout_ref.actor.use_dynamic_bsz="$USE_DYNAMIC_BATCH_SIZE" \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$MAX_TOKEN_LENGTH_PER_GPU" \
    actor_rollout_ref.actor.fsdp_config.param_offload="$PARAMETER_OFFLOAD" \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload="$OPTIMIZER_OFFLOAD" \
    actor_rollout_ref.actor.loss_agg_mode="$LOSS_AGGREGATION_MODE" \
    actor_rollout_ref.rollout.name="$ROLLOUT_BACKEND" \
    actor_rollout_ref.rollout.mode="$ROLLOUT_MODE" \
    actor_rollout_ref.rollout.load_format="$ROLLOUT_LOAD_FORMAT" \
    actor_rollout_ref.rollout.layered_summon="$LAYERED_SUMMON" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="$TENSOR_PARALLEL_SIZE" \
    actor_rollout_ref.rollout.gpu_memory_utilization="$GPU_MEMORY_UTILIZATION" \
    actor_rollout_ref.rollout.max_num_batched_tokens="$MAX_BATCHED_TOKENS" \
    actor_rollout_ref.rollout.max_num_seqs="$MAX_NUM_SEQS" \
    actor_rollout_ref.rollout.dtype="$ROLLOUT_DTYPE" \
    actor_rollout_ref.rollout.enable_chunked_prefill="$CHUNKED_PREFILL" \
    actor_rollout_ref.rollout.enforce_eager="$ENFORCE_EAGER" \
    actor_rollout_ref.rollout.free_cache_engine="$FREE_CACHE_ENGINE" \
    actor_rollout_ref.rollout.temperature="$ROLLOUT_TEMPERATURE" \
    actor_rollout_ref.rollout.top_k="$ROLLOUT_TOP_K" \
    actor_rollout_ref.rollout.top_p="$ROLLOUT_TOP_P" \
    actor_rollout_ref.rollout.ignore_eos="$ROLLOUT_IGNORE_EOS" \
    actor_rollout_ref.rollout.disable_log_stats="$ROLLOUT_DISABLE_LOG_STATS" \
    actor_rollout_ref.rollout.max_model_len="$ROLLOUT_MAX_MODEL_LEN" \
    actor_rollout_ref.rollout.n="$ROLLOUT_SAMPLES" \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$MAX_TOKEN_LENGTH_PER_GPU" \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="$MAX_TOKEN_LENGTH_PER_GPU" \
    actor_rollout_ref.ref.fsdp_config.param_offload="$PARAMETER_OFFLOAD" \
    trainer.critic_warmup="$CRITIC_WARMUP_STEPS" \
    trainer.logger="$LOGGER_BACKENDS" \
    trainer.val_before_train="$VALIDATE_BEFORE_TRAINING" \
    trainer.n_gpus_per_node="$NUM_GPUS" \
    trainer.nnodes="$NUM_NODES" \
    trainer.resume_mode="$RESUME_MODE" \
    trainer.save_freq="$SAVE_FREQUENCY" \
    trainer.test_freq="$TEST_FREQUENCY" \
    trainer.total_epochs="$TOTAL_EPOCHS" \
    trainer.total_training_steps="$TOTAL_TRAINING_STEPS" \
    trainer.default_local_dir="$OUTPUT_DIR"
