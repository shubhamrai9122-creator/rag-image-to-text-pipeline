"""Create the input document: a 10-page *scanned* PDF (image-only pages, no text layer).

Each page is drawn as a picture (text + a figure), given a slight tilt and grain like a
scanner would, and saved into a PDF. The pipeline must therefore use OCR to read it.

Run:  python make_scanned_pdf.py   ->  data/campus_handbook_scanned.pdf
"""
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_B = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
W, H = 1700, 2200  # 200 dpi, US Letter
HEADER = "NORTHBRIDGE INSTITUTE OF TECHNOLOGY | Campus Services Handbook 2026-27"
FOOTER = "For enrolled students only. Rules may change; check the notice board."
NOTICE = ("Important: Your student ID card must be shown at every service desk on campus. "
          "Lost ID cards are replaced at the Admin Office for a fee of Rs 300.")

PAGES = [
    ("Section 1: Library Timings and Membership", "clock", [
        "The Central Library is open from 8:00 am to 10:00 pm on weekdays and from 9:00 am to 6:00 pm on Saturdays. The library remains closed on Sundays and national holidays.",
        "During the end-semester examination weeks the reading hall stays open 24 hours, but book issue and return stop at 8:00 pm.",
        "Every enrolled student becomes a library member automatically. Undergraduate students may borrow up to 4 books at a time, and postgraduate students may borrow up to 6 books.",
        NOTICE,
    ]),
    ("Section 2: Borrowing, Renewals and Fines", "bars", [
        "Books are issued for 14 days. A book can be renewed twice, online or at the circulation desk, provided no other student has reserved it.",
        "The fine for a late return is Rs 5 per book per day for the first week and Rs 10 per book per day after that. Reference books and theses cannot be taken out of the library.",
        "If a book is lost, the student must pay twice the current price of the book plus a processing charge of Rs 100. Fines must be cleared before semester results are released.",
    ]),
    ("Section 3: Digital Library and E-Resources", "screen", [
        "Students can read e-journals and e-books through the Digital Library portal using their campus email ID. Off-campus access works through the VPN client provided by IT Services.",
        "The institute subscribes to IEEE Xplore, ScienceDirect and the ACM Digital Library. Downloading entire journal issues with scripts is not allowed and leads to the account being blocked for 30 days.",
        "Plagiarism checks for project reports are done with the Turnitin tool. Each student may submit up to 3 drafts per semester; requests go to the library help desk.",
    ]),
    ("Section 4: Wi-Fi and Network Access", "wifi", [
        "The campus Wi-Fi network is named NIT-Secure. Students log in with their roll number and the password sent to their campus email at admission.",
        "Each student may register a maximum of 3 devices on the network. The daily data limit is 5 GB; after the limit is reached the speed drops to 1 Mbps until midnight.",
        "Running torrent clients, personal routers or hotspots on campus is prohibited. A first violation suspends network access for 7 days.",
        NOTICE,
    ]),
    ("Section 5: Computer Labs", "grid", [
        "There are four computer labs, Lab A to Lab D, in the Academic Block. Lab A and Lab B are open from 9:00 am to 9:00 pm for self-study. Lab C and Lab D are used only for scheduled classes.",
        "Lab C has 40 workstations with NVIDIA RTX GPUs for machine learning courses. Students who need GPU time outside class must book a slot on the IT portal, with a limit of 4 hours per day.",
        "Food and drinks are not allowed inside the labs. Personal files saved on lab computers are erased every Sunday night, so students should store their work on the campus cloud drive.",
    ]),
    ("Section 6: Printing and Scanning", "printer", [
        "Printing is available in the library and in Lab A. Black-and-white printing costs Rs 2 per page and colour printing costs Rs 10 per page. Scanning to email is free.",
        "Every student receives a free print quota of 100 pages per semester. The quota resets at the start of each semester and unused pages do not carry forward.",
        "Print credit is topped up through the campus payment app. The minimum top-up amount is Rs 50.",
    ]),
    ("Section 7: IT Help Desk and Accounts", "headset", [
        "The IT Help Desk is in Room 104 of the Admin Block and is open from 9:30 am to 5:30 pm, Monday to Friday. Students can also raise a ticket at helpdesk.northbridge.edu.",
        "Most tickets are answered within 24 working hours. Password resets are handled instantly at the desk on showing a valid ID card.",
        "Campus email accounts stay active for 6 months after graduation. After that, the mailbox and the cloud drive are deleted permanently, so graduates should download their data in time.",
    ]),
    ("Section 8: Software and Licences", "disc", [
        "Students get free licences for Microsoft Office 365, MATLAB and AutoCAD for as long as they are enrolled. Licences are activated from the Software Centre page of the IT portal.",
        "Installing pirated or cracked software on campus computers or on the campus network is a disciplinary offence and can lead to a fine of Rs 5,000.",
        "Requests for new software in the labs must be sent by a faculty member at least 3 weeks before the start of the semester.",
    ]),
    ("Section 9: Study Rooms and Booking", "door", [
        "The library has 8 group study rooms on the second floor. Each room seats up to 6 students and has a whiteboard and a display screen.",
        "Rooms are booked through the library app for a maximum of 2 hours per booking and at most 2 bookings per week per student. A booking is cancelled if the group does not arrive within 15 minutes.",
        "Silence must be maintained in the main reading hall at all times. Mobile phone calls are allowed only in the corridor outside the library entrance.",
    ]),
    ("Section 10: Lost Items, Feedback and Contacts", "envelope", [
        "Items left in the library or labs are kept at the circulation desk for 30 days. Unclaimed items are then handed over to the Admin Office.",
        "Feedback about library and IT services can be given through the feedback form on the student portal. The Services Committee reviews feedback at the end of every month.",
        "For emergencies related to network outages, students can call the IT duty officer at extension 2200, available until 10:00 pm every day.",
        NOTICE,
    ]),
]


def wrap(draw, text, font, width):
    words, lines, line = text.split(), [], ""
    for w in words:
        t = (line + " " + w).strip()
        if draw.textlength(t, font=font) <= width:
            line = t
        else:
            lines.append(line)
            line = w
    lines.append(line)
    return lines


def figure(draw, kind, box):
    """Draw a simple illustration so every page carries an image."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    draw.rectangle(box, outline=90, width=4)
    if kind == "clock":
        draw.ellipse((cx - 120, cy - 120, cx + 120, cy + 120), outline=40, width=8)
        draw.line((cx, cy, cx, cy - 90), fill=40, width=8)
        draw.line((cx, cy, cx + 70, cy), fill=40, width=8)
    elif kind == "bars":
        for i, h in enumerate([80, 140, 200, 110, 170]):
            draw.rectangle((x0 + 80 + i * 110, y1 - 40 - h, x0 + 150 + i * 110, y1 - 40), fill=120)
    elif kind == "screen":
        draw.rectangle((cx - 170, cy - 110, cx + 170, cy + 90), outline=40, width=8)
        draw.rectangle((cx - 40, cy + 90, cx + 40, cy + 130), fill=40)
    elif kind == "wifi":
        for r in (60, 120, 180):
            draw.arc((cx - r, cy - r + 60, cx + r, cy + r + 60), 225, 315, fill=40, width=10)
        draw.ellipse((cx - 14, cy + 46, cx + 14, cy + 74), fill=40)
    elif kind == "grid":
        for i in range(4):
            for j in range(3):
                draw.rectangle((x0 + 70 + i * 140, y0 + 40 + j * 80, x0 + 170 + i * 140, y0 + 100 + j * 80), outline=60, width=5)
    elif kind == "printer":
        draw.rectangle((cx - 150, cy - 40, cx + 150, cy + 70), outline=40, width=8)
        draw.rectangle((cx - 90, cy - 120, cx + 90, cy - 40), outline=40, width=6)
        draw.rectangle((cx - 90, cy + 70, cx + 90, cy + 130), fill=160)
    elif kind == "headset":
        draw.arc((cx - 120, cy - 130, cx + 120, cy + 110), 180, 360, fill=40, width=10)
        draw.rectangle((cx - 140, cy - 20, cx - 90, cy + 70), fill=40)
        draw.rectangle((cx + 90, cy - 20, cx + 140, cy + 70), fill=40)
    elif kind == "disc":
        draw.ellipse((cx - 130, cy - 130, cx + 130, cy + 130), outline=40, width=8)
        draw.ellipse((cx - 30, cy - 30, cx + 30, cy + 30), fill=40)
    elif kind == "door":
        draw.rectangle((cx - 90, cy - 140, cx + 90, cy + 140), outline=40, width=8)
        draw.ellipse((cx + 45, cy - 10, cx + 65, cy + 10), fill=40)
    elif kind == "envelope":
        draw.rectangle((cx - 170, cy - 100, cx + 170, cy + 100), outline=40, width=8)
        draw.line((cx - 170, cy - 100, cx, cy + 20, cx + 170, cy - 100), fill=40, width=8)


def render(page_no, title, kind, paras):
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    f_small, f_title, f_body = ImageFont.truetype(FONT, 30), ImageFont.truetype(FONT_B, 50), ImageFont.truetype(FONT, 38)
    d.text((130, 90), HEADER, font=f_small, fill=60)
    d.line((130, 140, W - 130, 140), fill=120, width=2)
    d.text((130, 190), title, font=f_title, fill=0)
    figure(d, kind, (130, 290, 900, 690))
    d.text((130, 705), f"Figure {page_no}: {title.split(': ')[1]}", font=f_small, fill=80)
    y = 790
    for p in paras:
        for line in wrap(d, p, f_body, W - 260):
            d.text((130, y), line, font=f_body, fill=0)
            y += 52
        y += 34
    d.line((130, H - 170, W - 130, H - 170), fill=120, width=2)
    d.text((130, H - 150), FOOTER, font=f_small, fill=60)
    d.text((W // 2 - 80, H - 100), f"Page {page_no} of {len(PAGES)}", font=f_small, fill=60)
    # make it look scanned: slight tilt, grain, blur
    rnd = random.Random(page_no)
    img = img.rotate(rnd.uniform(-0.6, 0.6), fillcolor=255, resample=Image.BICUBIC)
    px = img.load()
    for _ in range(9000):
        x, yy = rnd.randrange(W), rnd.randrange(H)
        px[x, yy] = rnd.choice((150, 190, 215))
    return img.filter(ImageFilter.GaussianBlur(0.4))


def main():
    out = Path(__file__).parent / "data" / "campus_handbook_scanned.pdf"
    out.parent.mkdir(exist_ok=True)
    pages = [render(i + 1, t, k, p) for i, (t, k, p) in enumerate(PAGES)]
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=200)
    print(f"Wrote {out} ({len(pages)} image-only pages)")


if __name__ == "__main__":
    main()
