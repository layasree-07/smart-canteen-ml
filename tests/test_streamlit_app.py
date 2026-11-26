from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_streamlit_navigation_and_training_flow():
    app = Path(__file__).parents[1] / "app.py"
    test_app = AppTest.from_file(str(app), default_timeout=30).run()
    assert not test_app.exception
    pages = ["Home / Overview", "Dataset Management", "Exploratory Data Analysis",
             "Model Training", "Model Performance", "Demand Prediction",
             "Waste Analytics", "About Project"]
    for page in pages:
        test_app.radio(key="nav_page").set_value(page).run()
        assert not test_app.exception, f"{page}: {[e.message for e in test_app.exception]}"
    test_app.radio(key="nav_page").set_value("Model Training").run()
    test_app.button[0].click().run()
    assert not test_app.exception
    test_app.radio(key="nav_page").set_value("Model Performance").run()
    assert not test_app.exception
