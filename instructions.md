Running the Simulation

1. Visual Verification (Quick Test)
Run a single simulation with a live Pygame visualization to ensure the logic and movement patterns are working as expected.

Bash

`python workspace_clustering.py`

Controls: Press ESC to exit the window early.

Output: The terminal will display final cluster statistics upon completion.

2. Testing the Batch System
Before running a full-scale experiment, run a "mini-batch" to verify that data collection, metrics, and file saving are functioning correctly.

Automatic Test Command:

Bash

`python -c "import yaml; config = yaml.safe_load(open('config_clustering.yaml')); config['n_repetitions'] = 3; config['anti_agent_fractions'] = [0.0, 0.05]; config['max_timestep'] = 1000; yaml.dump(config, open('config_clustering_test.yaml', 'w'))"
python experiment_clustering.py --config config_clustering_test.yaml --output results_test`

3. Full Scale Experiment
Once verified, execute the complete experimental suite. This will run 210 simulations (30 repetitions for each fraction) at 10,000 timesteps each.

Bash

`python experiment_clustering.py`

Results: All data will be generated and stored in the results/ directory for post-analysis.