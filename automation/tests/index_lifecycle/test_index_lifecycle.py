"""Run the identical question in both workspaces before and after each change."""

import pytest

pytestmark = [pytest.mark.index_lifecycle, pytest.mark.rag]


def test_replace_and_remove_policy(index_profile, index_pair, save_index_report):
    primary, neighbor = index_pair
    assert primary.slug != neighbor.slug
    primary.replace(index_profile.original)
    neighbor.replace(index_profile.neighbor)
    rows = {"initial/A": primary.observe(), "initial/B": neighbor.observe()}

    primary.replace(index_profile.replacement)
    rows.update({"replaced/A": primary.observe(), "replaced/B": neighbor.observe()})

    primary.replace(None)
    rows.update({"deleted/A": primary.observe(), "deleted/B": neighbor.observe()})

    path, failures = save_index_report(rows)
    assert not failures, f"{failures} — see {path}"
