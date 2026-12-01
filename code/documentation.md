# MDP Modules

## mdp/dataset_schema.py

- Alternative — Represents a selectable alternative within a discrete choice dataset.
- Attribute — Defines alternative-specific explanatory variables and behavioural metadata.
- Covariate — Stores individual-specific covariates and categorical level information.
- Transformation — Describes mathematical transformations applicable to attributes.
- Taste — Represents generic or alternative-specific taste parameter structures.
- Asc — Defines metadata for alternative-specific constants (ASCs).
- DatasetSchema — Central schema container responsible for dataset entity validation, accessors, and modelling metadata management.

## mdp/task.py

- Task — Stores dataset-specific metadata, mappings, masks, and configuration required by the Delphos reinforcement learning framework.
- Task.from_yaml() — Builds a Task object from a dataset YAML configuration file, including mappings, availability variables, covariate levels, and framework tensors.

## mdp/state_builder.py

- StateLayout — Stores task-specific IDs, masks, and covariate level mappings used for state construction.
- TaskSpecification — Defines the active modelling components required to construct a state layout.
- StateLayoutBuilder — Converts task specifications into numerical IDs, masks, and framework-compatible state layouts for Delphos.
- StateLayoutBuilder.build() — Generates a fully resolved StateLayout object from a task specification.
- StateLayoutBuilder.summary() — Produces a formatted summary of mappings, IDs, and masks used during state construction.

## mdp/state_manager.py

- SpecificationTerm — Represents a single modelling term containing attribute, transformation, taste, and covariate identifiers.
- BackendSpecification — Stores a backend-compatible representation of a model specification and its unique key.
- StateManager — Encodes and decodes discrete choice model specifications into tensor-based state representations.
- StateManager.empty_state() — Creates an empty tensor state initialized with task attribute identifiers.
- StateManager.encode_terms() — Converts specification terms into a tensor-based state representation.
- StateManager.decode_state() — Converts tensor states back into structured specification terms.
- StateManager.encode_batch() — Encodes batches of specifications into batched tensors.
- StateManager.to_backend_specification() — Converts tensor states into backend-compatible specification objects.
- StateManager.\_build_legacy_key() — Generates legacy-compatible specification keys for caching and backend integration.

## mdp/action_manager.py

- Action — Represents a state transition action used to modify model specifications.
- Action.to_term() — Converts an action into a specification term representation.
- ActionManager — Manages the global action catalogue, action masking system, and valid state transitions.
- ActionManager.canonical_state_key() — Generates canonical state representations for trajectory tracking.
- ActionManager.get_task_action_mask() — Generates task-level valid action masks.
- ActionManager.get_state_action_mask() — Generates state-dependent grammar-valid action masks.
- ActionManager.get_repeated_action_mask() — Prevents redundant actions within the current state.
- ActionManager.get_trajectory_action_mask() — Prevents cyclic trajectories during an episode.
- ActionManager.get_action_masks() — Computes all masking layers and the final valid action mask.
- ActionManager.apply_action() — Applies a valid action and returns the resulting specification state.

## mdp/reward.py

- reward_function() — Computes the reinforcement learning reward associated with a model estimation outcome using log-likelihood and BIC improvements relative to baseline specifications.

## mdp/task_runtime.py

- TaskRuntime — Encapsulates the runtime components required for a specific task, including state and action managers.
- build_global_catalogue_inputs() — Builds the shared global ID catalogues used across tasks.
- build_task_runtime() — Constructs a runtime environment for a single task.
- build_task_runtimes() — Builds runtime environments and shared catalogues for multiple tasks.
- initial_terms_for_task() — Generates the initial specification terms used at the beginning of an episode.
- evaluate_final_terms() — Evaluates a final specification using the backend estimation environment and computes its reward.

# configs

## configs/task_registry.py

- TASKS — List of task configurations intended for multi-task RL training.
- INFERENCE_TASKS — List of task configurations reserved for zero-shot and few-shot transfer evaluation.

# Env

## env/specification_builder.py

- get_num_catalogue_attributes() — Returns the number of attributes available in the global catalogue.
- get_attribute_choices_by_position() — Retrieves valid alternative mappings for a given attribute position.
- parse_legacy_key() — Parses legacy specification keys into attribute, transformation, taste, and covariate vectors.
- \_get_covariates_dict() — Dynamically maps covariate names to their categorical levels using the YAML schema.
- \_validate_state_vectors() — Validates consistency of transformation, taste, and covariate vectors.
- \_transform_cov_option_index() — Maps transformation-covariate combinations into internal option indices.
- \_deduplicate_preserve_order() — Removes duplicate elements while preserving insertion order.
- options_count() — Generates Apollo parameter template structures for ASC, generic, and alternative-specific specifications.
- create_apollo_fixed() — Builds the list of parameters that remain fixed during Apollo estimation according to the current specification state.
- create_apollo_non_fixed() — Derives the active Apollo parameters estimated in the current specification.
- model_parameters_init() — Initializes the complete Apollo parameter space and starting values.
- utility_code() — Dynamically generates R utility equations from the active specification.
- apollo_probabilities_code() — Generates the complete Apollo probability function in R.
- build_apollo_probability_function() — Compiles the generated Apollo probability function into the active R session.

## env/apollo_runner.py

- \_bootstrap_delphos_logger() — Initializes the centralized Delphos logging system.
- get_apollo() — Lazily loads and caches the Apollo R package through rpy2.
- ensure_apollo_ready() — Verifies Apollo installation and R environment compatibility.
- validate_specification_inputs() — Validates Apollo parameter consistency before estimation.
- extract_model_summary() — Converts Apollo model outputs into a Pandas dataframe.
- run_apollo_estimation() — Executes the full Apollo estimation pipeline from specification to summary extraction.

## env/result_cache.py

- \_empty_rewards_df() — Creates an empty dataframe matching the canonical rewards cache schema.
- \_connect() — Opens a SQLite connection configured with WAL mode and concurrency-safe settings.
- \_ensure_column_exists() — Adds missing columns to existing SQLite tables for backward-compatible schema migration.
- initialize_rewards_db() — Creates and migrates the SQLite reward cache schema.
- ensure_result_columns() — Aligns dataframe columns with the canonical reward schema.
- \_coerce_outcome_types() — Standardizes dataframe datatypes for consistent cache storage.
- make_failed_outcome() — Creates a default failed-estimation result row.
- make_skipped_outcome() — Creates a default skipped-estimation result row for oversized or intentionally skipped specifications.
- normalise_new_outcomes() — Standardizes estimation outputs before caching.
- lookup_cached_result() — Retrieves cached estimation results using task/specification keys.
- spec_exists() — Fast existence check for cached specifications.
- upsert_rewards() — Inserts or updates reward outcomes efficiently using SQLite conflict resolution.
- load_all_rewards() — Loads cached rewards optionally filtered by task.
- delete_cached_result() — Removes a specific cached estimation outcome from the database.
- clear_rewards_db() — Deletes all cached estimation outcomes from the rewards table.
- RESULT_COLUMNS — Canonical column ordering used across all cached reward outcomes.
- TABLE_NAME — SQLite table name used for reward caching.

## env/environment.py

- \_bootstrap_delphos_logger() — Configures the shared Delphos console logger.
- \_find_project_root() — Detects the repository root directory automatically.
- \_resolve_project_path() — Resolves relative project paths into absolute paths.
- \_ensure_directory() — Creates directories recursively if missing.
- \_default_task_name() — Retrieves the canonical task name from the task schema.
- clean_apollo_outputs() — Removes temporary Apollo estimation artifacts.
- get_mnl_outcomes() — Main environment pipeline for Apollo estimation, caching, and reward retrieval.

# agent

## agent/dqn.py

- QNetwork — Feed-forward neural network used to approximate the action-value function Q(s,a).
- forward() — Predicts Q-values for all actions from a latent state representation.
- \_init_weights() — Applies Kaiming initialization to all linear layers.
- summary() — Returns architecture dimensions and trainable parameter count.

## agent/replay_buffer.py

- Transition — Container representing a single replay experience.
- make_replay_buffer() — Factory function for constructing replay buffers.
- \_TaskBalancedMixin — Shared multitask sampling utilities.
- UniformReplayBuffer — Standard experience replay with uniform sampling.
- SumTree — Efficient priority tree used by proportional PER.
- PrioritizedReplayBuffer — Proportional prioritized experience replay with importance sampling correction.
- RankBasedReplayBuffer — Rank-based prioritized replay buffer for more stable prioritization.
- sample_balanced() — Draws mini-batches evenly across tasks.
- update_priorities() — Updates replay priorities using TD errors.
- summary() — Returns replay buffer diagnostics and task statistics.

## agent/shared_representation.py

- ZStateConfig — Configuration object defining the state encoder architecture and grammar dimensions.
- TermEncoder — Encodes individual modelling terms (attribute, transform, taste, covariate) into dense vectors.
- \_BaseSpecificationEncoder — Shared framework for pooling term embeddings and incorporating task context.
- DeepSetEncoder — Permutation-invariant baseline encoder using independent term embeddings and pooling.
- SelfAttentionBlock — Transformer-style block for modelling interactions between specification terms.
- InteractionAwareEncoder — Attention-based encoder that captures dependencies between modelling decisions before pooling.
- count_parameters() — Utility for counting trainable model parameters.
- \_init_linear_weights() — Kaiming initialization for linear layers.
- summary() — Returns encoder architecture and parameter statistics.

## agent/delphos_agent.py

- DelphosAgent — Main Double-DQN agent used for assisted choice model specification.
- build_context_vector() — Builds task-specific attribute and covariate context masks.
- encode_terms() — Encodes a specification into a latent state representation.
- encode_many() — Batch version of state encoding for replay-buffer training.
- select_action() — Selects actions using epsilon-greedy or Boltzmann exploration.
- polyak*update*() — Softly updates the target network parameters.
- update_from_batch() — Performs a complete Double-DQN optimization step.
- summary() — Returns a concise overview of the agent configuration.

# training

## training/trainer.py

- MultiTaskTrainer — Main orchestration class responsible for training Delphos across multiple choice modelling tasks.
- get_task_horizon() — Computes task-specific episode horizons based on specification space size.
- architecture_summary() — Returns a complete summary of the training and network configuration.
- \_save_run_metadata() — Stores experiment metadata for reproducibility.
- run_episode() — Generates a specification trajectory by interacting with the modelling environment.
- distribute_terminal_reward() — Propagates terminal specification rewards backward through the episode.
- train() — Executes the full multi-task reinforcement learning workflow.
- debug_single_estimation() — Evaluates a specification directly from modelling terms.
- debug_single_estimation_from_backend_key() — Evaluates a specification from a serialized backend key.
- register_runtime() — Adds a new task runtime for transfer learning or unseen datasets.
- inference() — Freezes the agent and switches all networks to evaluation mode.
- run_inference_episode() — Generates specifications using a trained policy without learning.

# transfer

## transfer/transfer_utils.py

- load_pretrained_trainer() — Reconstructs a pretrained Delphos trainer from experiment metadata and checkpoints.
- get_tasks_and_runtimes() — Retrieves registered task-runtime pairs from a loaded trainer.
- merge_estimation_metrics() — Merges generated specifications with Apollo estimation outcomes stored in the reward cache.
- run_zero_shot_inference() — Evaluates pretrained agents on unseen tasks using multiple inference strategies.
- run_few_shot_inference() — Performs few-shot adaptation and evaluates transfer performance under different fine-tuning strategies.
- plot_pareto() — Creates an interactive Pareto-front visualization showing the trade-off between model complexity and predictive performance.

## transfer/transfer_evaluation.py

- run_transfer_evaluation() — Executes a transfer-learning evaluation scenario using greedy, stochastic, Boltzmann, top-k, or beam-search inference.
- compare_inference_modes() — Runs multiple inference strategies and combines the results into a single dataframe.
- summarize_transfer_df() — Produces aggregate statistics such as reward distributions and specification diversity.
- run_few_shot_adaptation() — Fine-tunes a copied pretrained agent on a new task and evaluates adaptation performance.
- \_episode_result_to_row() — Converts an episode result into a dataframe-compatible record.
- \_beam_result_to_row() — Converts a beam-search result into a dataframe-compatible record.

## transfer/run_transfer_benchmark.py

- main() — Runs the complete transfer-learning benchmark pipeline from the command line.

## transfer/inference_scenarios.py

- EpisodeResult — Stores the outcome of a single inference trajectory, including the final specification, reward, action sequence, and metadata.
- BeamResult — Stores the outcome of a beam-search candidate, including beam ranking, beam score, and final specification performance.
- \_run_single_episode() — Executes a single specification trajectory using greedy, stochastic, Boltzmann, or top-k action selection.
- run_greedy_episode() — Generates a specification using deterministic greedy action selection.
- run_stochastic_episode() — Generates a specification using epsilon-greedy exploration.
- run_boltzmann_episode() — Generates a specification by sampling actions from a softmax distribution over Q-values.
- run_topk_episode() — Generates a specification by sampling from the top-k highest-valued actions at each decision step.
- run_beam_search() — Explores multiple candidate specification trajectories simultaneously using beam search.
- run_few_shot_adaptation() — Fine-tunes a copied pretrained agent on a new task and evaluates adaptation performance over multiple episodes.

# utils

## utils/checkpointing.py

- resolve_resume_path() — Resolves the most recent valid checkpoint file from a given path or directory.
- save_checkpoint() — Saves a complete training checkpoint including model weights, optimizer state, episode count, and RNG states.
- load_state_dict_safely() — Loads a state dictionary into a PyTorch module while safely handling shape mismatches and missing keys.
- load_agent_checkpoint() — Loads an agent from a saved checkpoint with flexible modes (resume, finetune, policy_only) and safe state loading.

## utils/logging_utils.py

- get_delphos_logger() — Get or create a configured Delphos logger.
- create_run_directory() — Create a unique run directory.
- attach_file_logger() — Attach a rotating file handler to the specified logger.
- save_json() — Save a dictionary as a JSON file.
- flush_records() — Flush the accumulated training and buffer logs to disk.
