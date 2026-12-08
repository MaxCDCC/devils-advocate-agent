from devils_advocate import fetch_uk

XML = b"""<Legislation xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:title>Test Act 2000</dc:title>
<Primary><Body><Part><Number>Part 1</Number>
 <P1group><Title>Obstruction</Title>
  <P1 id="section-1"><Pnumber>1</Pnumber><P1para>
   <P2 id="section-1-1"><Pnumber>1</Pnumber><P2para><Text>A person who wilfully obstructs the highway<FootnoteRef Ref="f1">F1</FootnoteRef> commits an offence.</Text></P2para></P2>
   <P2 id="section-1-2"><Pnumber>2</Pnumber><P2para><Text>The penalty is a fine not exceeding level 3.</Text></P2para></P2>
   <P2 id="section-1-3" Status="Repealed"><Pnumber>3</Pnumber><P2para><Text>Old repealed subsection text here.</Text></P2para></P2>
  </P1para></P1></P1group>
 <P1group><Title>Old</Title><P1 id="section-2" Status="Repealed"><Pnumber>2</Pnumber><P1para><Text>. . . . .</Text></P1para></P1></P1group>
 <P1group><Title>Shell</Title><P1 id="section-3"><Pnumber>3</Pnumber><P1para><Text>. . . . .</Text></P1para></P1></P1group>
 <P1group><Title>Amends</Title><P1 id="section-4"><Pnumber>4</Pnumber><P1para><Text>In the 1980 Act insert the following words.</Text>
   <BlockAmendment><P1 id="section-9"><Pnumber>9</Pnumber><P1para><Text>Quoted text of some other law that is long enough.</Text></P1para></P1></BlockAmendment></P1para></P1></P1group>
 <P1group><Title>Territory</Title><P1 id="section-5" RestrictExtent="E+W"><Pnumber>5</Pnumber><P1para><Text>This version applies in England and Wales only.</Text></P1para></P1></P1group>
 <P1group><Title>Territory</Title><P1 id="section-5" RestrictExtent="S"><Pnumber>5</Pnumber><P1para><Text>This version applies in Scotland only, differently.</Text></P1para></P1></P1group>
</Part>
 <P1group><Title>Odd</Title><Pblock><P1 id="section-6"><Pnumber>6</Pnumber><P1para><Text>A provision nested under a block inside a group.</Text></P1para></P1></Pblock></P1group>
 <P1group><Title>NoId</Title><P1><Pnumber>7</Pnumber><P1para><Text>A provision that carries no id attribute at all.</Text></P1para></P1></P1group>
</Body>
<Schedules>
 <Schedule id="schedule-1"><Number>SCHEDULE 1</Number><TitleBlock><Title>Definitions</Title></TitleBlock>
  <ScheduleBody><P><Text>Highway means any way over which the public have a right of passage at all times.</Text></P></ScheduleBody></Schedule>
 <Schedule id="schedule-2"><Number>SCHEDULE 2</Number><TitleBlock><Title>Rights</Title></TitleBlock>
  <ScheduleBody><Part><P1group><Title>Right to life</Title>
   <P1 id="schedule-2-paragraph-1"><Pnumber>1</Pnumber><P1para><Text>Everyone has the right to life.</Text></P1para></P1></P1group></Part></ScheduleBody></Schedule>
<Schedule id="schedule-3"><Number>SCHEDULE 3</Number><TitleBlock><Title>Minor and consequential amendments</Title></TitleBlock>
  <ScheduleBody><P1group><Title>Other Act</Title><P1 id="schedule-3-paragraph-1"><Pnumber>1</Pnumber><P1para><Text>Omit section 17 of the Other Act, which concerns something else entirely.</Text></P1para></P1></P1group></ScheduleBody></Schedule>
</Schedules></Primary></Legislation>"""


def parse():
    return fetch_uk.parse_act(XML)


def test_title_and_coverage():
    title, sections, st = parse()
    assert title == "Test Act 2000"
    assert st["expected"] == 10 and st["accounted"] == 10          # BlockAmendment's P1 not counted
    assert (st["kept"], st["not_in_force"], st["empty"], st["amending"]) == (7, 1, 1, 1)
    assert st["rescued"] == 1 and st["no_id"] == 1


def test_footnote_markers_and_repealed_subsections_are_removed():
    s = {x["sid"]: x for x in parse()[1]}["section-1"]["text"]
    assert "F1" not in s and "Old repealed" not in s
    assert "(1) A person who wilfully obstructs the highway commits an offence." in s
    assert "(2) The penalty is a fine not exceeding level 3." in s


def test_block_amendment_is_not_a_provision():
    assert "section-9" not in {x["sid"] for x in parse()[1]}


def test_schedules_are_kept():
    sections = {x["sid"]: x for x in parse()[1]}
    assert "Right to life" in sections["schedule-2-paragraph-1"]["heading"]
    assert "SCHEDULE 2" in sections["schedule-2-paragraph-1"]["heading"]
    assert "Highway means" in sections["schedule-1"]["text"]       # schedule without numbered paragraphs


def test_entries_labels_urls_and_territorial_variants():
    title, sections, _ = parse()
    entries = fetch_uk.to_entries("ukpga/2000/1", title, sections)
    by_num = {e["number"]: e for e in entries}
    assert "5 [E+W]" in by_num and "5 [S]" in by_num
    assert len({e["id"] for e in entries}) == len(entries)
    assert by_num["1"]["url"] == "https://www.legislation.gov.uk/ukpga/2000/1/section/1"
    assert "Sch 2 para 1" in by_num


def test_label():
    assert fetch_uk.label("section-137") == "137"
    assert fetch_uk.label("regulation-5") == "reg 5"
    assert fetch_uk.label("schedule-1-paragraph-3") == "Sch 1 para 3"


def test_unreached_and_idless_provisions_are_kept_not_lost():
    title, sections, _ = parse()
    texts = " ".join(s["text"] for s in sections)
    assert "nested under a block" in texts and "carries no id attribute" in texts
    entries = fetch_uk.to_entries("ukpga/2000/1", title, sections)
    noid = next(e for e in entries if e["number"].startswith("unnumbered"))
    assert noid["url"] == "https://www.legislation.gov.uk/ukpga/2000/1"


def test_amending_schedules_are_not_indexed():
    assert "schedule-3-paragraph-1" not in {s["sid"] for s in parse()[1]}
