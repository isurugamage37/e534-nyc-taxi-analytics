"""
Test all dashboard pages using Streamlit AppTest.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = (
    Path(__file__).resolve().parent / "app.py"
)

PAGES = [
    "Overview",
    "Trip Patterns",
    "Tipping Analysis",
    "Geographic Analysis",
    "Data Quality & Ethics"
]


for page in PAGES:

    print("\n" + "=" * 60)

    print("Testing:", page)

    app = AppTest.from_file(
        str(APP_PATH),
        default_timeout=60
    )

    app.run()

    if app.exception:

        raise RuntimeError(
            f"Initial application error: "
            f"{app.exception}"
        )

    app.sidebar.radio[0].set_value(page)

    app.run()

    if app.exception:

        raise RuntimeError(
            f"Page failed: {page}\n"
            f"{app.exception}"
        )

    print("Result: PASSED")


print("\n" + "=" * 60)

print("All dashboard pages: PASSED")

print("Dashboard testing: SUCCESS")
