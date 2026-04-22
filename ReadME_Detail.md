NYU Commute Decision Tree -

A decision tree classifier that recommends the best NYU commute option: Walk, Subway or Shuttle.

It uses:
- NYU route data
- Live NYC rain detection
- Live NYC rush hour detection

What it does:
Type any two NYU locations, such as bobst -> tandon and the script will:
- Match the locations using aliases
- Pull the route details from the dataset
- Check whether it is raining in NYC
- Check whether it is rush hour in NYC
- Predict the best commute option with a decision tree

Example:
Enter starting point: bobst
Enter destination: tandon
From: Bobst Library
To: Tandon
Blocks: 18
Walk time: 60 min
Subway time: 28 min
Current conditions: Clear, Off-peak
Shuttle available: Yes
Recommended: Shuttle

Install and run:
pip3 install pandas scikit-learn matplotlib
python3 nyu_commut_decision_tree.py

Features learned -
The tree learns commute rules such as:
Short routes usually become Walk
Rain can shift close routes away from walking
Rush hour can shift longer routes toward Subway
If it is not rush hour and a shuttle exists, the model may choose Shuttle

Model behavior
The model is trained on:
blocks
raining
rush_hour
shuttle_available

The route times are still shown in the output, but they are no longer used as model features.

Training setup:
DecisionTreeClassifier(
    max_depth=3,
    min_samples_leaf=1,
    random_state=42
)

Project structure:
routes_data.py — route dataset
nyu_commut_decision_tree.py — main script
decision_tree.png — generated tree visualization

Some route pairs may not exist in the dataset, so the script can return “No route found” for missing combinations.

