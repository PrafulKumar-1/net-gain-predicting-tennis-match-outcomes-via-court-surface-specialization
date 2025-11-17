import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Synthetic Data: Player stats on different court surfaces
data = {
    'Player': ['A', 'A', 'A', 'B', 'B', 'B', 'C', 'C', 'C', 'D', 'D', 'D'],
    'Surface': ['Hard', 'Clay', 'Grass', 'Hard', 'Clay', 'Grass', 'Hard', 'Clay', 'Grass', 'Hard', 'Clay', 'Grass'],
    'WinRate': [0.6, 0.3, 0.5, 0.5, 0.7, 0.4, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8],
    'AvgAces': [7, 2, 9, 5, 1, 6, 3, 8, 2, 9, 4, 7],
    'AvgDoubleFaults': [2, 4, 1, 3, 2, 5, 4, 1, 3, 1, 5, 2],
    'BreakPointConversionRate': [0.4, 0.2, 0.6, 0.3, 0.5, 0.2, 0.2, 0.4, 0.1, 0.6, 0.1, 0.5],
    'FirstServePercentage': [0.65, 0.55, 0.7, 0.6, 0.75, 0.5, 0.55, 0.6, 0.45, 0.7, 0.4, 0.65],
    'Wins': [1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1] # 1 for win, 0 for loss (against a hypothetical opponent)
}

df = pd.DataFrame(data)

# Feature Engineering: Create surface-specific win rates
df_pivot = df.pivot_table(index='Player', columns='Surface', values=['WinRate', 'AvgAces', 'AvgDoubleFaults', 'BreakPointConversionRate', 'FirstServePercentage'], aggfunc='mean')
df_pivot.columns = ['_'.join(col).strip() for col in df_pivot.columns.values]
df_pivot = df_pivot.reset_index()

# Prepare data for model training
X = df_pivot.drop('Player', axis=1)
y = df_pivot.index  # Using player index as a proxy for player identity in this simplified example

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train a Random Forest Classifier model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

# Example Prediction: Match between Player A and Player B on Hard court
# Create a hypothetical match scenario
player_a = 'A'
player_b = 'B'
surface = 'Hard'

# Extract player stats for the specified surface
player_a_stats = df_pivot[df_pivot['Player'] == player_a].drop('Player', axis=1)
player_b_stats = df_pivot[df_pivot['Player'] == player_b].drop('Player', axis=1)

# Simple comparison: Predict winner based on win rate on the specified surface
# In a real scenario, you'd feed both players' stats into the trained model
if player_a_stats['WinRate_' + surface].values[0] > player_b_stats['WinRate_' + surface].values[0]:
    predicted_winner = player_a
else:
    predicted_winner = player_b

print(f"Predicted winner of {player_a} vs {player_b} on {surface} court: {predicted_winner}")