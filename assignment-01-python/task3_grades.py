import matplotlib.pyplot as plt


FILE_NAME = "grades.csv"
student_data = {}

print(f"Reading data from {FILE_NAME}...")
try:
    with open(FILE_NAME, "r", encoding="utf-8") as file:
        # 过滤空行，使后续行号和有效记录一一对应。
        lines = [line.strip() for line in file if line.strip()]
except FileNotFoundError:
    print(f"Error: The file '{FILE_NAME}' was not found.")
    raise

if not lines:
    raise ValueError("The grade file is empty")

# 从表头读取科目，而不是在处理逻辑中重复硬编码五个科目。
subjects = [subject.strip() for subject in lines[0].split(",")[1:]]
data_rows = lines[1:]
print("Data read successfully!")

print("Processing and structuring data...")
for row_number, row in enumerate(data_rows, start=2):
    parts = [part.strip() for part in row.split(",")]
    if len(parts) != len(subjects) + 1:
        raise ValueError(
            f"Invalid grade record on line {row_number}: {row}"
        )

    name = parts[0]
    scores = {
        subject: int(score)
        for subject, score in zip(subjects, parts[1:])
    }
    student_data[name] = {
        "scores": scores,
        "average": sum(scores.values()) / len(scores),
    }

print("Data processed successfully!")
print("Sample student data:", list(student_data.items())[:2])

print("\n--- Performing Data Analysis ---")

# 边界是 >= 90，因此平均分恰好为 90 的 Bob 也应被选中。
top_students = [
    name
    for name, data in student_data.items()
    if data["average"] >= 90
]
print("Students with average >= 90:", top_students)

# 边界是 < 60；恰好 60 分不属于低于 60 分。
failing_students = [
    name
    for name, data in student_data.items()
    if any(score < 60 for score in data["scores"].values())
]
print("Students with at least one failing grade (<60):", failing_students)

# 对每个科目在全部学生上求算术平均数。
subject_averages = {
    subject: sum(
        data["scores"][subject] for data in student_data.values()
    )
    / len(student_data)
    for subject in subjects
}
print("Average score per subject:", subject_averages)

# max 的 key 函数指定按 Physics 成绩比较，返回对应学生姓名。
top_physics_student = max(
    student_data,
    key=lambda name: student_data[name]["scores"]["Physics"],
)
print("Student with highest Physics score:", top_physics_student)

print("Generating student average score bar chart...")
student_names = list(student_data.keys())
average_scores = [
    student_data[name]["average"] for name in student_names
]

# 下面保持已执行 Notebook 的原始纵向柱状图实现。
plt.figure(figsize=(12, 7))
bars = plt.bar(student_names, average_scores, color="#4C78A8")
plt.title("Student Average Scores", fontsize=16)
plt.xlabel("Student Name", fontsize=12)
plt.ylabel("Average Score", fontsize=12)
plt.ylim(0, 100)
plt.xticks(rotation=45, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.35)
plt.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
plt.tight_layout()
plt.show()

print("Chart displayed. Task completed!")
