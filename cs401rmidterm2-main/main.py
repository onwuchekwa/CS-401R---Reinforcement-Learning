from Player import HumanPlayer, OptPlayer, RandomPlayer, PPOPlayer, GRPOPlayer
from TicTacToe import TicTacToe
from matplotlib import pyplot as plt

game = TicTacToe()


# you can use this to test if the environment is working correctly
# p1 = HumanPlayer('X')
# p2 = OptPlayer('O')

# result = game.play(p1, p2, print_game=True)
# print(result)

# uncomment this when you're ready to train and play against the RL player
# p2 = OptPlayer('X')
# p1 = RLPlayer('O')
# p1.train(eta_type = 'standard', N = 500, gamma = .1, epsilon = .001, opponent_policy = 'random', max_iterations = 1000, use_pickle=False, verbose=True)
# print('Training complete')
import matplotlib.pyplot as plt
def evaluate_performance(player, opponent, num_games=100):
    """Evaluate performance against an opponent and plot results."""
    wins = 0
    losses = 0
    ties = 0
    win_rates = []
    loss_rates = []
    tie_rates = []
    for i in range(1, num_games + 1):
        game = TicTacToe()
        if player.letter == 'X':
            result = game.play(player, opponent, print_game=False)
        else:
            result = game.play(opponent, player, print_game=False)
        if result == player.letter:
            wins += 1
        elif result == opponent.letter:
            losses += 1
        else:
            ties += 1
        win_rates.append(wins / i)
        loss_rates.append(losses / i)
        tie_rates.append(ties / i)
    return {
        f"{player.name} wins": wins,
        f"{opponent.name} wins": losses,
        'ties': ties,
        f'{player.name} win rate': wins / num_games,
        f'{opponent.name} loss rate': losses / num_games,
        'tie rate': ties / num_games
    }

def main(from_scratch=True, ppo=True, grpo=True):
    #run PPO training and evaluation
    if from_scratch:
         #remove existing model files if any
        import os
        if os.path.exists('data/ppo_policy_X.pkl'):
            os.remove('data/ppo_policy_X.pkl')
        if os.path.exists('data/ppo_policy_O.pkl'):
            os.remove('data/ppo_policy_O.pkl')
        if os.path.exists('data/grpo_policy_X.pkl'):
            os.remove('data/grpo_policy_X.pkl')
        if os.path.exists('data/grpo_policy_O.pkl'):
            os.remove('data/grpo_policy_O.pkl')
    if ppo:
        print("Initializing PPO Players")
        ppo_x = PPOPlayer('X')
        ppo_o = PPOPlayer('O')
    if grpo:
        print("Initializing GRPO Players")
        grpo_x = GRPOPlayer('X')
        grpo_o = GRPOPlayer('O')
    print("Initializing Optimal Players")
    opt_x = OptPlayer('X')
    opt_o = OptPlayer('O')
    if ppo:
        print("Training PPO Players")
        ppo_x.train(num_episodes=500, num_actors=50, time_steps=8, eta=0.05, opponent_policy='random', validation_games=50)
        ppo_o.train(num_episodes=500, num_actors=50, time_steps=8, eta=0.05, opponent_policy='random', validation_games=50)
        print("Evaluating PPO X vs Optimal O")
        results_ppo_x_vs_opt_o = evaluate_performance(ppo_x, opt_o, num_games=100)
        print("Evaluating PPO O vs Optimal X")
        results_ppo_o_vs_opt_x = evaluate_performance(ppo_o, opt_x, num_games=100)
        print("Evaluating PPO X vs PPO O")
        results_ppo_x_vs_ppo_o = evaluate_performance(ppo_x, ppo_o, num_games=100)
        print("PPO X vs Optimal O Results:")
        print(results_ppo_x_vs_opt_o)
        print("PPO O vs Optimal X Results:")
        print(results_ppo_o_vs_opt_x)
        print("PPO X vs PPO O Results:")
        print(results_ppo_x_vs_ppo_o)
    if grpo:
        print("Training GRPO Players")
        grpo_x.train(num_episodes=500, M=1, eta=0.05, opponent_policy='random', validation_games=50)
        grpo_o.train(num_episodes=500, M=1, eta=0.05, opponent_policy='random', validation_games=50)
        print("Evaluating GRPO X vs Optimal O")
        results_grpo_x_vs_opt_o = evaluate_performance(grpo_x, opt_o, num_games=100)
        print("Evaluating GRPO O vs Optimal X")
        results_grpo_o_vs_opt_x = evaluate_performance(grpo_o, opt_x, num_games=100)
        print("Evaluating GRPO X vs GRPO O")
        results_grpo_x_vs_grpo_o = evaluate_performance(grpo_x, grpo_o, num_games=100)
        print("GRPO X vs Optimal O Results:")
        print(results_grpo_x_vs_opt_o)
        print("GRPO O vs Optimal X Results:")
        print(results_grpo_o_vs_opt_x)
        print("GRPO X vs GRPO O Results:")
        print(results_grpo_x_vs_grpo_o)

if __name__ == "__main__":
    import sys
    args = sys.argv
    #if -s is in args, run from scratch
    from_scratch = '-s' in args
    ppo = '-p' in args or not ('-g' in args)
    grpo = '-g' in args or not ('-p' in args)
    main(from_scratch, ppo, grpo)