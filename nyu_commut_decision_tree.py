import difflib
import json
import urllib.request
from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
import matplotlib.pyplot as plt

from routes_data import BASE_DATA


ALIASES = {
    "bobst": "Bobst Library",
    "bobst library": "Bobst Library",
    "kimmel": "Kimmel Center",
    "kimmel center": "Kimmel Center",
    "silver": "Silver Center",
    "silver center": "Silver Center",
    "stern": "Stern",
    "courant": "Courant",
    "tisch": "Tisch",
    "gallatin": "Gallatin",
    "wash sq east": "Washington Square East",
    "washington square east": "Washington Square East",
    "wse": "Washington Square East",
    "astor": "Astor Place",
    "astor place": "Astor Place",
    "union": "Union Square",
    "union square": "Union Square",
    "soho": "SoHo",
    "west village": "West Village",
    "east village": "East Village",
    "noho": "NoHo",
    "flatiron": "Flatiron",
    "chelsea": "Chelsea",
    "madison square": "Madison Square Park",
    "madison square park": "Madison Square Park",
    "bryant": "Bryant Park",
    "bryant park": "Bryant Park",
    "grand central": "Grand Central",
    "times": "Times Square",
    "times square": "Times Square",
    "battery": "Battery Park",
    "battery park": "Battery Park",
    "tandon": "Tandon",
    "jacobs": "Jacobs Academic Building",
    "jacobs academic building": "Jacobs Academic Building",
    "rogers": "Rogers Hall",
    "rogers hall": "Rogers Hall",
    "370 jay": "370 Jay Street",
    "jay street": "370 Jay Street",
    "370 jay street": "370 Jay Street",
    "wunsch": "Wunsch Hall",
    "wunsch hall": "Wunsch Hall",
    "othmer": "Othmer Hall",
    "othmer hall": "Othmer Hall",
    "brooklyn commons": "Brooklyn Commons",
    "metrotech": "MetroTech",
    "langone": "NYU Langone",
    "nyu langone": "NYU Langone",
    "grossman": "Grossman School of Medicine",
    "grossman school of medicine": "Grossman School of Medicine",
    "tisch hospital": "Tisch Hospital",
    "kimmel pavilion": "Kimmel Pavilion",
    "rusk": "Rusk Rehabilitation",
    "rusk rehabilitation": "Rusk Rehabilitation",
    "hassenfeld": "Hassenfeld Children's Hospital",
    "hassenfeld children's hospital": "Hassenfeld Children's Hospital",
}

FEATURE_COLS = [
    "blocks",
    "raining",
    "rush_hour",
    "shuttle_available",
]


def normalize_text(text):
    return " ".join(str(text).strip().lower().split())


def canonicalize(text):
    return ALIASES.get(normalize_text(text), str(text).strip())


def decide_label(blocks, walk_minutes, subway_minutes, raining, rush_hour, shuttle_available):
    if blocks < 6:
        if raining == 1:
            return "Subway"
        return "Walk"
    else:
        if rush_hour == 1:
            return "Subway"
        return "Shuttle" if shuttle_available == 1 else "Subway"


def simulate_route_variants(base_rows):
    simulated = []
    seen = set()
    weather_patterns = [(0, 0), (0, 1), (1, 0), (1, 1)]

    for row in base_rows:
        origin, destination, blocks, walk_minutes, subway_minutes, _, _, shuttle_available, _ = row

        route_key = (origin, destination)
        if route_key in seen:
            continue
        seen.add(route_key)

        for raining, rush_hour in weather_patterns:
            decision = decide_label(
                blocks,
                walk_minutes,
                subway_minutes,
                raining,
                rush_hour,
                shuttle_available,
            )
            simulated.append([
                origin,
                destination,
                blocks,
                walk_minutes,
                subway_minutes,
                raining,
                rush_hour,
                shuttle_available,
                decision,
            ])

    return simulated


def build_dataframe():
    cols = [
        "origin",
        "destination",
        "blocks",
        "walk_minutes",
        "subway_minutes",
        "raining",
        "rush_hour",
        "shuttle_available",
        "decision",
    ]
    simulated_rows = simulate_route_variants(BASE_DATA)
    df = pd.DataFrame(simulated_rows, columns=cols)
    return df.drop_duplicates().reset_index(drop=True)


def best_match(user_text, choices):
    if not user_text:
        return None

    candidate = canonicalize(user_text)
    norm_candidate = normalize_text(candidate)
    normalized_choices = {normalize_text(c): c for c in choices}

    if norm_candidate in normalized_choices:
        return normalized_choices[norm_candidate]

    partial = [c for c in choices if norm_candidate in normalize_text(c)]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        return sorted(partial, key=len)[0]

    close = difflib.get_close_matches(candidate, choices, n=1, cutoff=0.6)
    if close:
        return close[0]

    close_norm = difflib.get_close_matches(
        norm_candidate,
        list(normalized_choices.keys()),
        n=1,
        cutoff=0.6,
    )
    if close_norm:
        return normalized_choices[close_norm[0]]

    return None


def get_current_raining_nyc():
    url = (
        "https://api.open-meteo.com/v1/forecast"
        "?latitude=40.7128&longitude=-74.0060"
        "&current=precipitation,rain,showers,snowfall"
        "&timezone=America%2FNew_York"
    )

    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
            current = data.get("current", {})
            precipitation = float(current.get("precipitation", 0) or 0)
            rain = float(current.get("rain", 0) or 0)
            showers = float(current.get("showers", 0) or 0)
            snowfall = float(current.get("snowfall", 0) or 0)
            return 1 if (precipitation > 0 or rain > 0 or showers > 0 or snowfall > 0) else 0
    except Exception:
        return 0


def get_current_rush_hour_nyc():
    now_nyc = datetime.now(ZoneInfo("America/New_York")).time()
    if time(7, 0) <= now_nyc <= time(10, 0):
        return 1
    if time(16, 0) <= now_nyc <= time(19, 0):
        return 1
    return 0


def train_model(df):
    X = df[FEATURE_COLS]
    y = df["decision"]
    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=1, random_state=42)
    model.fit(X, y)
    return model


def lookup_route(df, origin_text, destination_text):
    origins = sorted(df["origin"].unique().tolist())
    destinations = sorted(df["destination"].unique().tolist())

    origin = best_match(origin_text, origins)
    destination = best_match(destination_text, destinations)

    if origin is None:
        return None, f"No match found for origin '{origin_text}'. Try: bobst, kimmel, tandon, etc."
    if destination is None:
        return None, f"No match found for destination '{destination_text}'. Try: bobst, kimmel, tandon, etc."

    routes = df[(df["origin"] == origin) & (df["destination"] == destination)]
    if routes.empty:
        return None, f"No route found from {origin} to {destination}."

    return routes.iloc[0], None


def predict_route(model, route_row, raining_now, rush_hour_now):
    sample = pd.DataFrame([{
        "blocks": route_row["blocks"],
        "raining": raining_now,
        "rush_hour": rush_hour_now,
        "shuttle_available": route_row["shuttle_available"],
    }])

    pred = model.predict(sample)[0]
    probs = model.predict_proba(sample)[0]
    prob_dict = {cls: round(float(p), 3) for cls, p in zip(model.classes_, probs)}
    return pred, prob_dict


def main():
    df = build_dataframe()
    model = train_model(df)

    print("\nNYU COMMUTE DECISION TREE")
    print("Learned Decision Tree Rules:\n")
    print(export_text(model, feature_names=FEATURE_COLS))

    origin_input = input("\nEnter starting point (bobst, kimmel, tandon, etc.): ").strip()
    destination_input = input("Enter destination: ").strip()

    if not origin_input or not destination_input:
        print("Both origin and destination are required.")
        return

    if normalize_text(origin_input) == normalize_text(destination_input):
        print("Origin and destination are the same. Recommended decision: Walk (0 minutes).")
        return

    route, err = lookup_route(df, origin_input, destination_input)
    if err:
        print(err)
        return

    raining_now = get_current_raining_nyc()
    rush_hour_now = get_current_rush_hour_nyc()
    pred, probs = predict_route(model, route, raining_now, rush_hour_now)

    print("\nROUTE DETAILS:")
    print(f"From: {route['origin']}")
    print(f"To: {route['destination']}")
    print(f"Blocks: {int(route['blocks'])}")
    print(f"Walk time: {int(route['walk_minutes'])} min")
    print(f"Subway time: {int(route['subway_minutes'])} min")
    print(f"Current conditions: {'Rain' if raining_now else 'Clear'}, {'Rush hour' if rush_hour_now else 'Off-peak'}")
    print(f"Shuttle available: {'Yes' if route['shuttle_available'] else 'No'}")

    print("\nPREDICTION:")
    print(f"Recommended: {pred}")
    print("Class probabilities:", probs)

    plt.figure(figsize=(14, 8))
    plot_tree(
        model,
        feature_names=FEATURE_COLS,
        class_names=model.classes_,
        filled=True,
        rounded=True,
        fontsize=10,
    )
    plt.title("NYU Commute Decision Tree")
    plt.tight_layout()
    plt.savefig("decision_tree.png", dpi=300, bbox_inches="tight")
    plt.show()

    print("\nTree visualization saved as 'decision_tree.png'")


if __name__ == "__main__":
    main()