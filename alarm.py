import re
rows = [
    ("请设八点", "八"), ("九点叫我", "九"), ("我要七点的闹钟", "七"),
    ("八点改成九点", "九"), ("九点改成八点", "八"),
    ("七点，不对，还是七点", "七"),
    ("八点那个不用设", "取消"), ("不要九点的闹钟", "取消"),
    ("七点，算了，都别设", "取消"),
    ("八点，不对", "追问"), ("七点还是九点呢，我没想好", "追问"),
    ("帮我设个闹钟", "追问"),
]
def last(text):
    found = re.findall("([七八九])点", text)
    return found[-1] if found else "追问"

def revised(text):
    if any(word in text for word in ("不用设", "不要", "别设")):
        return "取消"
    if text.endswith("不对") or "没想好" in text:
        return "追问"
    return last(text)

for rule in (last, revised):
    correct = sum(rule(x) == y for x, y in rows)
    print(rule.__name__, correct, len(rows))
assert revised("不要八点，改成九点") != "九"
