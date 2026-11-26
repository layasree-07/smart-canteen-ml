"""Reproducibly generate clearly synthetic demonstration records."""
from datetime import date, timedelta
import csv
import math
import random
from pathlib import Path

ITEMS = {"Vegetable Biryani": (68, 0.10), "Masala Dosa": (54, 0.13),
         "Paneer Wrap": (43, 0.16), "Lemon Rice": (39, 0.12), "Veg Noodles": (47, 0.18)}


def generate_sample(path, days=240, seed=17):
    rng = random.Random(seed)
    start = date(2025, 1, 1)
    events = {date(2025, 1, 26): "Campus Festival", date(2025, 3, 8): "Sports Day",
              date(2025, 5, 20): "Graduation", date(2025, 7, 15): "Orientation"}
    holidays = {date(2025, 1, 26), date(2025, 3, 14), date(2025, 5, 1)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["date", "food_item", "day_of_week", "is_holiday", "temperature",
               "special_event", "units_sold", "prepared_quantity", "waste_quantity"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for offset in range(days):
            current = start + timedelta(days=offset)
            weekday = current.weekday()
            holiday = current in holidays
            event = events.get(current, "None")
            temperature = round(24 + 7 * math.sin(2 * math.pi * offset / 180) + rng.gauss(0, 2.3), 1)
            for item, (base, waste_rate) in ITEMS.items():
                seasonal = 1 + 0.11 * math.sin(2 * math.pi * offset / 90)
                weekday_factor = [0.88, 0.96, 1.02, 1.06, 1.12, 0.83, 0.72][weekday]
                weather_factor = 1.05 if item in ("Lemon Rice", "Veg Noodles") and temperature > 29 else 1
                event_factor = 1.22 if event != "None" else 1
                holiday_factor = 0.62 if holiday else 1
                sold = max(0, round(base * seasonal * weekday_factor * weather_factor * event_factor * holiday_factor + rng.gauss(0, 5)))
                prepared = max(sold, round(sold * (1 + waste_rate + rng.uniform(-0.025, 0.06))))
                waste = prepared - sold
                writer.writerow({"date": current.isoformat(), "food_item": item,
                                 "day_of_week": current.strftime("%A"), "is_holiday": str(holiday).lower(),
                                 "temperature": temperature, "special_event": event,
                                 "units_sold": sold, "prepared_quantity": prepared,
                                 "waste_quantity": waste})
    return path
