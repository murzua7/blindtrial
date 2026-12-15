import torch

def utility(train_x, train_y, best_x, best_y, test_x, mean_test_y, std_test_y, cost_test_y, budget_used, budget_total):
    # Calculate remaining budget
    remaining_budget = budget_total - budget_used

    # Adjust the mean based on uncertainty 
    risk_factor = std_test_y / (std_test_y + 1e-10)
    adjusted_mean = mean_test_y * (1 - risk_factor)

    # Improvement over the best observed value
    improvement_score = adjusted_mean - best_y

    # Calculate cost-effectiveness with exponential decay based on evaluation costs
    cost_effectiveness = (improvement_score / (cost_test_y + 1e-10)) * torch.exp(-cost_test_y / (remaining_budget + 1e-10))

    # Historical risk/variance for budget scaling
    historical_variance = torch.var(train_y, unbiased=False)
    budget_scaling = remaining_budget / (remaining_budget + historical_variance + 1e-10)

    # Combine cost-effectiveness with budget scaling
    final_utility = cost_effectiveness * budget_scaling

    # Normalize the utility values
    utility_value = (final_utility - torch.min(final_utility)) / (torch.max(final_utility) - torch.min(final_utility) + 1e-10)

    return utility_value
