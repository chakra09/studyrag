"""Builds the small sample corpus in data/sample/ so the project can be tried
(and evaluated) without anyone's real course material.

  os-unit-notes.pdf        typed lecture notes: headings, a comparison table,
                           a worked example
  os-past-paper-2079.pdf   a past exam paper, Group A / Group B with marks
  os-disk-scheduling-scan.pdf
                           one page that is only an image (a "phone scan"),
                           so the OCR path gets exercised

Run:  python scripts/make-samples.py
"""

from pathlib import Path

import pymupdf
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parent.parent / "data" / "sample"
styles = getSampleStyleSheet()
H1, H2, BODY = styles["Heading1"], styles["Heading2"], styles["BodyText"]
BODY.leading = 14

NOTES = [
    ("h1", "Unit 1: Processes"),
    (
        "p",
        "A process is a program in execution. A program is a passive entity stored on disk, while a "
        "process is active: it has a program counter, a stack, a data section and a heap.",
    ),
    ("h2", "Process Control Block"),
    (
        "p",
        "The operating system represents every process with a process control block (PCB). The PCB stores "
        "the process state, program counter, CPU registers, scheduling information such as priority, memory "
        "management information, accounting information and the list of open files.",
    ),
    ("h2", "Process States"),
    (
        "p",
        "As a process executes it moves between five states: new, ready, running, waiting and terminated. "
        "A process in the ready state is waiting to be assigned to a CPU, while a process in the waiting state "
        "is waiting for some event such as I/O completion.",
    ),
    (
        "p",
        "Switching the CPU from one process to another is called a context switch. During a context switch the "
        "kernel saves the state of the old process in its PCB and loads the saved state of the new process. "
        "Context-switch time is pure overhead because the system does no useful work while switching.",
    ),
    ("break", None),
    ("h1", "Unit 2: CPU Scheduling"),
    (
        "p",
        "The CPU scheduler selects a process from the ready queue and allocates the CPU to it. Scheduling "
        "algorithms are compared using CPU utilization, throughput, turnaround time, waiting time and response "
        "time. Turnaround time is the interval from submission of a process to its completion, and waiting time "
        "is the total time a process spends in the ready queue.",
    ),
    ("h2", "First-Come, First-Served (FCFS)"),
    (
        "p",
        "FCFS is the simplest algorithm: the process that requests the CPU first is allocated the CPU first. It is "
        "non-preemptive. Its main problem is the convoy effect, where short processes wait behind one long "
        "CPU-bound process, which lowers CPU and device utilization.",
    ),
    ("h2", "Shortest-Job-First (SJF)"),
    (
        "p",
        "SJF allocates the CPU to the process with the smallest next CPU burst. SJF is provably optimal because "
        "it gives the minimum average waiting time for a given set of processes. The difficulty is knowing the "
        "length of the next CPU burst, which is usually predicted using an exponential average of previous "
        "bursts. The preemptive version is called shortest-remaining-time-first.",
    ),
    ("h2", "Round Robin (RR)"),
    (
        "p",
        "Round Robin is designed for time-sharing systems. Each process gets a small unit of CPU time called a "
        "time quantum, usually 10 to 100 milliseconds, after which it is preempted and added to the tail of the "
        "ready queue. If the time quantum is very large, RR behaves like FCFS. If the time quantum is very small, "
        "the overhead of context switching becomes too high.",
    ),
    ("h2", "Priority Scheduling"),
    (
        "p",
        "Priority scheduling gives the CPU to the process with the highest priority. Its major problem is "
        "starvation (indefinite blocking), where low-priority processes may never execute. The solution is "
        "aging, which gradually increases the priority of processes that have waited in the system for a long "
        "time.",
    ),
    ("h2", "Comparison of Scheduling Algorithms"),
    (
        "table",
        [
            ["Algorithm", "Preemptive?", "Starvation possible?", "Main drawback"],
            ["FCFS", "No", "No", "Convoy effect"],
            ["SJF", "Optional (SRTF)", "Yes", "Next burst length unknown"],
            ["Round Robin", "Yes", "No", "Performance depends on quantum"],
            ["Priority", "Optional", "Yes", "Starvation, fixed by aging"],
        ],
    ),
    ("h2", "Worked Example"),
    (
        "p",
        "Consider three processes P1, P2 and P3 arriving at time 0 with burst times 24, 3 and 3 milliseconds. "
        "Under FCFS in the order P1, P2, P3 the waiting times are 0, 24 and 27, so the average waiting time is "
        "17 milliseconds. Under SJF the order is P2, P3, P1, the waiting times are 0, 3 and 6, and the average "
        "waiting time drops to 3 milliseconds.",
    ),
    ("break", None),
    ("h1", "Unit 3: Process Synchronization"),
    (
        "p",
        "A race condition occurs when several processes access and manipulate shared data concurrently and the "
        "outcome depends on the particular order in which the access takes place.",
    ),
    ("h2", "The Critical-Section Problem"),
    (
        "p",
        "A solution to the critical-section problem must satisfy three requirements. Mutual exclusion: if one "
        "process is executing in its critical section, no other process can be executing in its critical "
        "section. Progress: if no process is in its critical section, the selection of the next process to enter "
        "cannot be postponed indefinitely. Bounded waiting: there is a limit on the number of times other "
        "processes can enter their critical sections after a process has requested entry.",
    ),
    ("h2", "Semaphores"),
    (
        "p",
        "A semaphore S is an integer variable that is accessed only through two atomic operations, wait() and "
        "signal(). The value of a counting semaphore can range over an unrestricted domain, while a binary "
        "semaphore can only be 0 or 1 and behaves like a mutex lock. Semaphores can be used to solve the "
        "producer-consumer (bounded-buffer) problem using the semaphores mutex, empty and full.",
    ),
    ("break", None),
    ("h1", "Unit 4: Deadlocks"),
    (
        "p",
        "A deadlock is a situation in which a set of processes are blocked because each process is holding a "
        "resource and waiting for another resource held by some other process in the set.",
    ),
    ("h2", "Necessary Conditions"),
    (
        "p",
        "A deadlock can arise only if four conditions hold simultaneously: mutual exclusion, hold and wait, no "
        "preemption, and circular wait. These are known as the Coffman conditions. Preventing any one of the "
        "four conditions is enough to prevent deadlock.",
    ),
    ("h2", "Methods for Handling Deadlocks"),
    (
        "p",
        "There are four approaches. Deadlock prevention makes sure at least one necessary condition cannot hold. "
        "Deadlock avoidance requires advance information about the maximum resources each process may request "
        "and only grants requests that keep the system in a safe state. Deadlock detection and recovery lets "
        "deadlocks happen, detects them with a wait-for graph or detection algorithm, and recovers by "
        "terminating processes or preempting resources. Finally, most operating systems including Linux and "
        "Windows simply ignore the problem, which is called the ostrich algorithm.",
    ),
    ("h2", "Banker's Algorithm"),
    (
        "p",
        "The Banker's algorithm is a deadlock avoidance algorithm for multiple instances of each resource type. "
        "It uses the data structures Available, Max, Allocation and Need, where Need = Max - Allocation. A state "
        "is safe if there exists a safe sequence in which every process can obtain its remaining need and "
        "finish. A request is granted only if the resulting state is safe.",
    ),
    ("break", None),
    ("h1", "Unit 5: Memory Management"),
    ("h2", "Paging"),
    (
        "p",
        "Paging is a memory-management scheme that permits the physical address space of a process to be "
        "noncontiguous. Physical memory is divided into fixed-sized blocks called frames and logical memory "
        "into blocks of the same size called pages. Every logical address is divided into a page number and a "
        "page offset, and the page number is used as an index into the page table.",
    ),
    ("h2", "Translation Look-aside Buffer"),
    (
        "p",
        "Because the page table is kept in main memory, every data access would need two memory accesses. The "
        "translation look-aside buffer (TLB) is a small, fast associative cache of recent page-table entries. "
        "The effective access time is EAT = h x (TLB time + memory time) + (1 - h) x (TLB time + 2 x memory "
        "time), where h is the TLB hit ratio.",
    ),
    ("h2", "Fragmentation"),
    (
        "p",
        "External fragmentation exists when there is enough total free memory to satisfy a request but it is not "
        "contiguous. It is solved by compaction or by paging. Internal fragmentation is memory that is "
        "allocated to a process but not used, for example the unused part of the last page of a process. "
        "Paging has no external fragmentation but can have internal fragmentation.",
    ),
    ("break", None),
    ("h1", "Unit 6: Virtual Memory"),
    (
        "p",
        "Virtual memory separates logical memory from physical memory, so a program can be larger than "
        "physical memory. It is commonly implemented with demand paging, where a page is loaded only when it is "
        "referenced. A reference to a page that is not in memory causes a page fault.",
    ),
    ("h2", "Page Replacement Algorithms"),
    (
        "p",
        "FIFO page replacement replaces the oldest page in memory. FIFO suffers from Belady's anomaly: for some "
        "reference strings the number of page faults increases when the number of frames is increased. The "
        "optimal algorithm replaces the page that will not be used for the longest period of time; it has the "
        "lowest fault rate but cannot be implemented because it needs future knowledge. LRU replaces the page "
        "that has not been used for the longest period of time and does not suffer from Belady's anomaly.",
    ),
    ("h2", "Thrashing"),
    (
        "p",
        "A process is thrashing if it spends more time paging than executing. Thrashing happens when a process "
        "does not have enough frames for its active pages. The working-set model prevents thrashing by giving "
        "each process enough frames for its working set, the set of pages referenced in the most recent delta "
        "page references, and suspending a process if the total demand exceeds available frames.",
    ),
]

PAPER = [
    ("h1", "Operating Systems: Past Board Exam 2079"),
    (
        "p",
        "Full marks: 60. Pass marks: 24. Time: 3 hours. Attempt all questions. Figures in the margin indicate full marks.",
    ),
    ("h2", "Group A: Long Answer Questions"),
    (
        "p",
        "1. Define deadlock. Explain the four necessary conditions for a deadlock to occur and describe how the "
        "Banker's algorithm avoids deadlock. [2+4+4]",
    ),
    (
        "p",
        "2. Three processes arrive at time 0 with burst times 24, 3 and 3 ms. Draw Gantt charts and compute the "
        "average waiting time using FCFS and SJF scheduling. Which algorithm is better and why? [10]",
    ),
    ("h2", "Group B: Short Answer Questions"),
    ("p", "3. What is thrashing? How does the working-set model prevent it? [5]"),
    ("p", "4. Differentiate between internal fragmentation and external fragmentation. [5]"),
    ("p", "5. Explain Belady's anomaly. Which page replacement algorithm suffers from it? [5]"),
    ("p", "6. What are the three requirements of a solution to the critical-section problem? [5]"),
    ("p", "7. How does the time quantum affect the performance of Round Robin scheduling? [5]"),
    ("p", "8. Write short notes on: (a) Translation look-aside buffer (b) Process control block [2.5+2.5]"),
]

SCAN_TEXT = [
    ("Unit 7: Disk Scheduling", 20),
    ("Disk scheduling decides the order in which pending disk", 13),
    ("I/O requests are served. The goal is to reduce seek time.", 13),
    ("SSTF (shortest seek time first) serves the request closest", 13),
    ("to the current head position, but it can cause starvation.", 13),
    ("SCAN, also called the elevator algorithm, moves the head", 13),
    ("from one end of the disk to the other, serving requests on", 13),
    ("the way, then reverses direction. C-SCAN returns to the", 13),
    ("beginning without serving requests on the return trip,", 13),
    ("which gives a more uniform waiting time.", 13),
]


def build(path, items):
    doc = SimpleDocTemplate(
        str(path), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm, bottomMargin=2 * cm
    )
    story = []
    for kind, val in items:
        if kind == "h1":
            story.append(Paragraph(val, H1))
        elif kind == "h2":
            story.append(Paragraph(val, H2))
        elif kind == "p":
            story += [Paragraph(val, BODY), Spacer(1, 6)]
        elif kind == "break":
            story.append(PageBreak())
        elif kind == "table":
            t = Table(val, hAlign="LEFT", colWidths=[3.2 * cm, 3.4 * cm, 3.6 * cm, 5.8 * cm])
            t.setStyle(
                TableStyle(
                    [
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ]
                )
            )
            story += [t, Spacer(1, 10)]

    def footer(canvas, d):
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(A4[0] - 2.2 * cm, 1.2 * cm, str(d.page))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def build_scan(path):
    """Write the text into a normal PDF page, render it to a slightly rotated
    grey image, and put only that image into a new PDF. No text layer left."""
    src = pymupdf.open()
    page = src.new_page()
    y = 80
    for line, size in SCAN_TEXT:
        page.insert_text((60, y), line, fontsize=size, fontname="helv")
        y += size * 2
    pix = page.get_pixmap(dpi=200, colorspace=pymupdf.csGRAY)
    out = pymupdf.open()
    p = out.new_page()
    p.insert_image(p.rect, stream=pix.tobytes("png"), rotate=0)
    out.save(path)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    build(OUT / "os-unit-notes.pdf", NOTES)
    build(OUT / "os-past-paper-2079.pdf", PAPER)
    build_scan(OUT / "os-disk-scheduling-scan.pdf")
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("*.pdf"))))
