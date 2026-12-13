def load_books(filename):
    """读取逗号分隔的图书记录，并构造以书名为键的嵌套字典。"""
    books = {}
    try:
        with open(filename, "r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                # 跳过空行，避免空记录干扰解析。
                if not line.strip():
                    continue

                parts = [part.strip() for part in line.strip().split(",")]
                if len(parts) != 3:
                    raise ValueError(
                        f"Invalid book record on line {line_number}: "
                        f"{line.rstrip()}"
                    )

                title, author, stock_text = parts
                stock = int(stock_text)
                if stock < 0:
                    raise ValueError(
                        f"Stock cannot be negative on line {line_number}"
                    )
                books[title] = {"author": author, "stock": stock}
    except FileNotFoundError:
        print("File not found! Please check the path.")
    return books


def search_book(books, title):
    """按书名查询；不存在时返回题目指定的字符串。"""
    return books.get(title, "Not found")


def list_books_with_stock(books, min_stock):
    """返回库存量不低于阈值的书名，注意边界条件是 >=。"""
    return [
        title
        for title, info in books.items()
        if info["stock"] >= min_stock
    ]


def borrow_book(books, title):
    """仅在图书存在且库存为正时借出一本。"""
    if title not in books or books[title]["stock"] <= 0:
        return False
    books[title]["stock"] -= 1
    return True


def save_books(filename, books):
    """按原始逗号分隔格式写回，保证保存后仍可由 load_books 读取。"""
    try:
        with open(filename, "w", encoding="utf-8") as file:
            for title, info in books.items():
                file.write(f"{title},{info['author']},{info['stock']}\n")
    except OSError as error:
        print("Error saving file:", error)
        raise


def return_book(books, title):
    """图书存在时归还一本；不存在时不创建新记录。"""
    if title not in books:
        return False
    books[title]["stock"] += 1
    return True


def run_tests():
    """覆盖查询、筛选、借还书和持久化读回的八组断言。"""
    filename = "books.txt"
    books = load_books(filename)

    # 1. 查询存在的图书。
    assert search_book(books, "Python Basics") == {
        "author": "John Smith",
        "stock": 5,
    }

    # 2. 查询不存在的图书。
    assert search_book(books, "Nonexistent Book") == "Not found"

    # 3. 筛选库存量大于等于 3 的图书。
    assert set(list_books_with_stock(books, 3)) == {
        "Python Basics",
        "Machine Learning Intro",
        "Algorithms Unlocked",
        "Artificial Intelligence",
        "Natural Language Processing",
    }

    # 4. 正常借书后库存必须恰好减 1。
    assert borrow_book(books, "Deep Learning in Practice") is True
    assert books["Deep Learning in Practice"]["stock"] == 1

    # 5. 库存为 0 时借阅失败，库存不能变成负数。
    assert borrow_book(books, "Data Science Practice") is False

    # 6. 不存在的图书不能借阅。
    assert borrow_book(books, "Nonexistent Book") is False

    # 7. 正常还书后库存必须恰好加 1。
    assert return_book(books, "Artificial Intelligence") is True
    assert books["Artificial Intelligence"]["stock"] == 4

    # 8. 写入后重新加载，验证磁盘文件与内存状态一致。
    save_books("books_updated.txt", books)
    updated_books = load_books("books_updated.txt")
    assert updated_books["Deep Learning in Practice"]["stock"] == 1
    assert updated_books["Artificial Intelligence"]["stock"] == 4

    print("All tests passed!")


run_tests()
