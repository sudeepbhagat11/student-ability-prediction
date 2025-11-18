# import pandas as pd
# import numpy as np

# np.random.seed(42)

# num_samples = 5000      # increased dataset size
# num_questions = 18

# data = pd.DataFrame()

# data["ID"] = np.arange(1, num_samples+1)

# # Random "question responses" 0–4 (like aptitude test responses)
# for q in range(num_questions):
#     data[f"Q{q+1}"] = np.random.randint(0, 5, num_samples)

# # Slope and percentile
# data["slope"] = np.random.normal(10, 5, num_samples).astype(int)
# data["percentile"] = np.random.randint(0, 100, num_samples)

# # Random extra column "20" (your original code drops this)
# data[20] = np.random.randint(0, 100, num_samples)

# # SAVE TO FILE
# data.to_excel("data_5000.xlsx", index=False)

# print("Generated dataset saved as data_5000.xlsx")
# print("Shape:", data.shape)








import numpy as np
import pandas as pd

def generate_realistic_data(num_students=5000, num_questions=18, seed=42):
    np.random.seed(seed)

    # Student ability levels (normal distribution)
    ability = np.random.normal(loc=0, scale=1, size=num_students)

    # Question difficulty (range: easy to hard)
    difficulty = np.linspace(-2, 2, num_questions)

    data = pd.DataFrame()
    data["ID"] = np.arange(1, num_students + 1)

    # Generate IRT-based responses
    for q in range(num_questions):
        # Probability of correct response
        p_correct = 1 / (1 + np.exp(-(ability - difficulty[q])))

        # Convert probability → 0–4 score
        # higher probability => higher score
        scores = np.random.binomial(n=4, p=p_correct)

        data[f"Q{q+1}"] = scores

    # Derive "slope" and "percentile" realistically

    # Slope = ability * 10 + noise
    data["slope"] = (ability * 10 + np.random.normal(0, 3, num_students)).astype(int)

    # Percentile = rank of ability
    data["percentile"] = pd.qcut(ability, 100, labels=False)

    # Extra column (kept for compatibility)
    data[20] = np.random.randint(0, 100, num_students)

    # Save the dataset
    data.to_excel("data_realistic.xlsx", index=False)
    print("Generated dataset: data_realistic.xlsx")
    print(data.head())

if __name__ == "__main__":
    generate_realistic_data()
