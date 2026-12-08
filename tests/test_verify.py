from devils_advocate import verify

READ = [("Highways Act 1980 137", " " + verify.norm("If a person, without lawful authority or excuse, "
        "in any way wilfully obstructs the free passage along a highway he is guilty of an offence "
        "and liable to a fine not exceeding level 3 on the standard scale.") + " ")]
OTHER = [("Theft Act 1968 1", " " + verify.norm("A person is guilty of theft if he dishonestly "
         "appropriates property belonging to another.") + " ")]


def test_norm_ignores_case_punctuation_spacing():
    assert verify.norm("Level  3, (a)") == "level 3 a"


def test_only_marked_quotes_are_extracted():
    plea = 'He said "this is my own phrase of many words" and «wilfully obstructs the free passage» ok.'
    assert verify.extract_quotes(plea) == ["wilfully obstructs the free passage"]


def test_short_quotes_skipped_unless_digits():
    plea = "«Highway» and «level 3» and «not exceeding £2»"
    assert verify.extract_quotes(plea) == ["level 3", "not exceeding £2"]


def test_unmarked_long_quotes_are_reported():
    plea = 'He used "a very long phrase in plain quotes that looks like law" and «four words are enough».'
    assert len(verify.extract_unmarked(plea)) == 1


def test_fragments_split_on_ellipsis_and_brackets():
    fr = verify.fragments("wilfully obstructs ... the free passage along [a] highway he is guilty")
    assert fr == ["the free passage along", "highway he is guilty"]


def test_verified():
    r = verify.verify_quotes("«wilfully obstructs the free passage along a highway»", READ, OTHER)
    assert r[0]["verdict"] == "VERIFIED" and r[0]["where"] == ["Highways Act 1980 137"]


def test_verified_with_ellipsis_and_odd_spacing():
    r = verify.verify_quotes("«without lawful authority or excuse ... guilty of an offence»", READ, OTHER)
    assert r[0]["verdict"] == "VERIFIED"


def test_unread():
    r = verify.verify_quotes("«dishonestly appropriates property belonging to another»", READ, OTHER)
    assert r[0]["verdict"] == "UNREAD" and r[0]["where"] == ["Theft Act 1968 1"]


def test_not_found_when_altered():
    r = verify.verify_quotes("«wilfully obstructs the free passage along a pavement»", READ, OTHER)
    assert r[0]["verdict"] == "NOT_FOUND"


def test_amount_is_checked():
    r = verify.verify_quotes("«not exceeding level 9»", READ, OTHER)
    assert r[0]["verdict"] == "NOT_FOUND"
