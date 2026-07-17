import pandas as pd
import random

data = []

for _ in range(120):

    study_hours = round(random.uniform(1, 10), 1)

    attendance = random.randint(60, 100)

    previous_marks = random.randint(40, 95)

    assignment_score = random.randint(5, 10)

    marks = (
        study_hours * 4
        + attendance * 0.25
        + previous_marks * 0.35
        + assignment_score * 2
    )

    marks += random.randint(-5, 5)

    marks = max(35, min(100, round(marks)))

    data.append([
        study_hours,
        attendance,
        previous_marks,
        assignment_score,
        marks
    ])

df = pd.DataFrame(data, columns=[
    "Study_Hours",
    "Attendance",
    "Previous_Marks",
    "Assignment_Score",
    "Final_Marks"
])

df.to_csv("dataset/student_performance.csv", index=False)

print("Dataset created successfully!")