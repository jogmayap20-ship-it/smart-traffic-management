# evaluate_agent.py
from signal_optimizer import SignalOptimizer
import random

def evaluate_trained_agent():
    optimizer = SignalOptimizer()
    optimizer.load_model("q_table.npy")
    
    # Turn off exploration so it only uses learned knowledge
    optimizer.epsilon = 0.0 
    
    queues = {'NS': 12, 'EW': 4}
    current_phase = 'NS'
    total_wait = 0
    
    print("=== EVALUATING TRAINED Q-LEARNING AGENT ===")
    
    for t in range(1, 16):
        action, state = optimizer.choose_q_action(queues)
        if action == 1:
            current_phase = 'EW' if current_phase == 'NS' else 'NS'
            
        green_time = optimizer.calculate_actuated_green(queues, current_phase)
        
        # Simulate traffic change
        if current_phase == 'NS':
            queues['NS'] = max(0, queues['NS'] - random.randint(3, 6))
            queues['EW'] += random.randint(2, 5)
        else:
            queues['EW'] = max(0, queues['EW'] - random.randint(3, 6))
            queues['NS'] += random.randint(2, 5)
            
        step_wait = queues['NS'] + queues['EW']
        total_wait += step_wait
        print(f"Step {t}: Phase={current_phase}, Queues={queues}, Total Waiting={step_wait}")
        
    print(f"\nEvaluation Complete! Cumulative Traffic Wait Score: {total_wait}")

if __name__ == "__main__":
    evaluate_trained_agent()