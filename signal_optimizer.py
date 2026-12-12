# signal_optimizer.py
import numpy as np

class SignalOptimizer:
    def __init__(self, yellow_time=3, min_green=5, max_green=30):
        self.yellow_time = yellow_time
        self.min_green = min_green
        self.max_green = max_green
        
        # Q-Learning Matrix: (NS_state, EW_state, action)
        self.q_table = np.zeros((3, 3, 2))
        self.alpha = 0.1   
        self.gamma = 0.9   
        self.epsilon = 0.2 

    def _discretize_queue(self, queue_count):
        if queue_count < 5:
            return 0
        elif queue_count < 12:
            return 1
        else:
            return 2

    def calculate_actuated_green(self, queue_lengths, active_direction):
        target_queue = queue_lengths.get(active_direction, 0)
        calculated_time = target_queue * 1.5 
        return int(max(self.min_green, min(self.max_green, calculated_time)))

    def choose_q_action(self, queue_lengths):
        ns_state = self._discretize_queue(queue_lengths.get('NS', 0))
        ew_state = self._discretize_queue(queue_lengths.get('EW', 0))

        if np.random.uniform(0, 1) < self.epsilon:
            action = np.random.choice([0, 1]) 
        else:
            action = np.argmax(self.q_table[ns_state, ew_state]) 

        return action, (ns_state, ew_state)

    def update_q_table(self, state, action, reward, next_state):
        ns_s, ew_s = state
        next_ns_s, next_ew_s = next_state
        
        old_val = self.q_table[ns_s, ew_s, action]
        next_max = np.max(self.q_table[next_ns_s, next_ew_s])
        
        self.q_table[ns_s, ew_s, action] = (1 - self.alpha) * old_val + self.alpha * (reward + self.gamma * next_max)

    def save_model(self, filepath="q_table.npy"):
        """Saves the trained Q-table matrix to disk."""
        np.save(filepath, self.q_table)

    def load_model(self, filepath="q_table.npy"):
        """Loads a pre-trained Q-table matrix from disk."""
        try:
            self.q_table = np.load(filepath)
        except FileNotFoundError:
            print("No saved Q-table found, starting fresh.")