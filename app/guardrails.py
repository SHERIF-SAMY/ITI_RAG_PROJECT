def guardrail_check(query):
    banned_keywords = ["illegal", "fraud", "exploit"]

    for word in banned_keywords:
        if word in query.lower():
            return False, "Query violates safety policy."

    return True, None
