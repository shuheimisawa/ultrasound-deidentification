"""A second session of a study, as a person saves it: another input folder, and the same output folder."""

from in_browser import choose, expect
from test_study import folders_in, listed, names, save
from test_study import visit as session_of
from ultrasound_deidentification.app.start import StartPage


def test_a_second_session_from_setup_to_the_copies(visit, tmp_path):
    out, second = tmp_path / "study", tmp_path / "july"
    save(session_of(tmp_path / "january" / "Smith").parent, out)
    session_of(second / "Smith", "20200710", 1)
    session_of(second / "Garcia", "20200711", 2, number="88456", name="Roe^Richard")
    front = StartPage(tmp_path)
    page = visit(front)
    says, rows = page.locator("#study-says"), page.locator("#tree tbody tr")
    page.locator("#from").fill(str(second))
    page.locator("#from").press("Tab")
    expect(rows).to_contain_text(["folder_01", "folder_02"])
    expect(says).to_be_hidden()

    # The same output folder as the first time: that is all there is to do
    page.locator("#to").fill(str(out))
    page.locator("#to").press("Tab")
    expect(says).to_contain_text("Holds 1 patient from other input folders.")
    expect(says).to_contain_text("The same patient ID keeps the same new name")
    expect(page.locator("#to-says")).to_be_hidden()  # it takes its place, so that nothing below moves
    expect(rows).to_contain_text(["folder_02", "folder_03"])  # after those of the first session
    page.locator("#to").fill(str(tmp_path / "elsewhere"))
    expect(says).to_be_hidden()
    page.locator("#to").press("Tab")
    expect(rows).to_contain_text(["folder_01", "folder_02"])
    page.locator("#to").fill(str(out))
    page.locator("#to").press("Tab")
    expect(says).to_be_visible()

    page.get_by_label("Make one folder for each patient").check()
    expect(page.locator("#tree")).to_be_hidden()
    page.locator("#begin").click()
    page.wait_for_selector("body[data-group='0 1']")
    assert front.layout == "by patient"
    page.wait_for_timeout(900)
    page.keyboard.press("Enter")
    page.locator("#save:enabled").click()
    expect(page.locator("#saving-setup")).to_contain_text("Each patient has one folder.")
    page.locator("#saving-yes").click()
    expect(page.locator("#saved-text")).to_contain_text("1 patient was there already")
    expect(page.locator("#last-search")).to_contain_text("Residual-identifier check of the new files:")
    [first] = folders_in(out)["folder_01"]
    [other] = {*names(out)} - {first}
    assert names(out).count(first) == 2 and len(listed(out)) == 3
    assert folders_in(out) == {"folder_01": {first}, first: {first}, other: {other}}


def test_the_folder_of_the_last_time_is_told_about_at_once(visit, tmp_path):
    out, second = tmp_path / "study", session_of(tmp_path / "july" / "Smith", seed=1).parent
    save(session_of(tmp_path / "january"), out)
    save(second, out)
    page = visit(StartPage(tmp_path))
    choose(page, second)  # Enter begins, so the way back shows both folders
    page.wait_for_selector("body[data-scan]")
    page.get_by_role("button", name="Setup", exact=True).click()
    expect(page.locator("#to")).to_have_value(str(out))
    expect(page.locator("#study-says")).to_contain_text("Holds 1 patient")
