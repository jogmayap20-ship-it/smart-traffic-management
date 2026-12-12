# main_prototype.py
from signal_optimizer import SignalOptimizer
import random

def run_full_pipeline():
    optimizer = SignalOptimizer()
    
    print("=== STEP 1: TRAINING THE AGENT ==py")
    for ep in range(1, 51): # Train for 50 episodes
        current_phase = 'NS'
        queues = {'NS': random.randint(5, 15), 'EW': random.randint(2, 10)}
        
        for t in range(1, 16):
            action, state = optimizer.choose_q_action(queues)
            if action == 1:
                current_phase = 'EW' if current_phase == 'NS' else 'NS'
                
            green_time = optimizer.calculate_actuated_green(queues, current_phase)
            
            if current_phase == 'NS':
                queues['NS'] = max(0, queues['NS'] - random.randint(3, 6))
                queues['EW'] += random.randint(2, 5)
            else:
                queues['EW'] = max(0, queues['EW'] - random.randint(3, 6))
                queues['NS'] += random.randint(2, 5)
                
            reward = -(queues['NS'] + queues['EW'])
            next_state = (
                optimizer._discretize_queue(queues['NS']),
                optimizer._discretize_queue(queues['EW'])
            )
            optimizer.update_q_table(state, action, reward, next_state)
            
    # Save the trained brain
    optimizer.save_model("q_table.npy")
    print("Training complete! Model saved to q_table.npy.\n")
    
    print("=== STEP 2: EVALUATING TRAINED AGENT (Exploitation Mode) ===")
    optimizer.epsilon = 0.0  # Turn off random exploration
    queues = {'NS': 12, 'EW': 4}
    current_phase = 'NS'
    total_wait = 0
    
    for t in range(1, 16):
        action, state = optimizer.choose_q_action(queues)
        if action == 1:
            current_phase = 'EW' if current_phase == 'NS' else 'NS'
            print(f"  [!] Phase Switched to {current_phase}_GREEN at Step {t}")
            
        green_time = optimizer.calculate_actuated_green(queues, current_phase)
        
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
    run_full_pipeline()