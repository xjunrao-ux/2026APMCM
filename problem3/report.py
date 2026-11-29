"""Formatting helpers for the Question 3 and 4 reports."""


def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers),
                       *["| "+" | ".join(map(str,row))+" |" for row in rows]])
