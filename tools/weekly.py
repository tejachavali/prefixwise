"""Draft weekly notes from the repository root without changing the checkout."""

import re
import subprocess


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def changes(log):
    for commit in log.split("\0"):
        if not commit.strip():
            continue
        subject, _, body = commit.strip().partition("\n")
        merge = re.match(r"Merge pull request (#\d+) from ", subject)
        if merge and body.strip():
            yield f"{body.strip().splitlines()[0]} ({merge[1]})"
        else:
            yield subject


if __name__ == "__main__":
    tag = output("git", "describe", "--tags", "--first-parent", "--abbrev=0",
                 "--match", "v[0-9]*.[0-9]*.[0-9]*", "--exclude", "*-*")
    notes = output("awk", "-v", "v=Unreleased", "-f", ".github/release-notes.awk", "CHANGELOG.md")
    log = output("git", "log", "--first-parent", "--reverse", "--format=%s%n%b%x00", f"{tag}..HEAD")
    print("## Unreleased\n")
    print(notes)
    print(f"\n## Changes since {tag} (review before publishing)\n")
    for title in changes(log):
        print(f"- {title}")
    if not log:
        print("No new commits.")
