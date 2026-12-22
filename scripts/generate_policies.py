"""Generate searchable fictional PDF policies with stable page references."""
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.pdfgen import canvas
from data_config import POLICY_DIR

POLICIES = {
    'Travel_Policy.pdf': ('Travel and expense policy', [
        ('Scope and definitions', [
            'This policy applies to all employees of fictional Meridian Demo Systems. It is effective from 1 November 2026 for the example dataset.',
            'Travel expenses include business transportation and accommodation categorized as travel in the expense register. Meals and equipment are separate categories and do not count toward the travel limit.',
            'Each expense is attributed to the calendar month of its expense date, not the date the claim is submitted.']),
        ('Approvals and records', [
            'Business travel requires department manager approval. Employees must keep valid receipts for travel claims.',
            'The expense register records employee ID, category, amount in INR and expense date. It does not record receipt or approval status; those checks cannot be completed from the register alone.',
            'Finance reviews each calendar month separately. For this demo, no exceptions to the travel limit are recorded.']),
        ('Monthly travel expenditure limit', [
            'The monthly travel expense limit is INR 25,000 per employee per calendar month.',
            'Sum all travel-category expenses for each employee within the relevant calendar month. A total strictly greater than INR 25,000 exceeds the limit. A total exactly equal to INR 25,000 is compliant with the monetary limit.',
            'Meals and equipment must not be included. Expenses from previous or subsequent months must not be included. Excess expenditure equals the travel total minus INR 25,000 when the total exceeds the limit.',
            'Monetary-limit compliance is not proof of full policy compliance: approval and receipt requirements must be checked separately.'])]),
    'HR_Policy.pdf': ('Employee leave policy', [
        ('Annual leave and sick leave', [
            'Full-time employees are entitled to 20 days of paid annual leave per calendar year and 10 days of paid sick leave per calendar year.',
            'Annual leave requires manager approval. Sick leave lasting more than 3 consecutive working days requires a medical certificate.',
            'Employees may carry forward a maximum of 5 unused annual leave days into the next calendar year. Sick leave cannot be carried forward.',
            'The demo employee register does not contain individual leave balances or leave transactions.'])]),
    'Reimbursement_Policy.pdf': ('Expense reimbursement policy', [
        ('Claim submission and reimbursement', [
            'Employees must submit expense claims within 30 calendar days of the expense date and attach valid receipts.',
            'Finance aims to reimburse approved claims within 10 working days of approval. This is a target, not a guaranteed payment date.',
            'Expenses for personal purchases are not eligible for reimbursement. Travel spending limits are defined in the separate Travel and expense policy.',
            'The demo database does not track claim submission dates, receipt status, approval status or reimbursement status.'])])
}

class StableCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        kwargs['invariant'] = 1
        super().__init__(*args, **kwargs)

def generate_policies(directory: Path = POLICY_DIR):
    directory.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='PolicyTitle', fontName='Helvetica-Bold', fontSize=24, leading=29, textColor=colors.HexColor('#17324D'), spaceAfter=22))
    styles.add(ParagraphStyle(name='PolicySection', fontName='Helvetica-Bold', fontSize=15, leading=20, textColor=colors.HexColor('#126C65'), spaceAfter=15))
    styles.add(ParagraphStyle(name='PolicyBody', fontName='Helvetica', fontSize=12, leading=19, textColor=colors.HexColor('#263746'), spaceAfter=15))
    def footer(c, doc):
        w, h = A4
        c.setFillColor(colors.HexColor('#126C65'))
        c.setFont('Helvetica-Bold', 10)
        c.drawString(50, h-44, 'MERIDIAN DEMO SYSTEMS  /  INTERNAL POLICY')
        c.setStrokeColor(colors.HexColor('#B9CFD1'))
        c.line(50,h-54,w-50,h-54)
        c.line(50,52,w-50,52)
        c.setFillColor(colors.HexColor('#526778'))
        c.setFont('Helvetica',9)
        c.drawString(50,36,'FICTIONAL TRAINING DATA  |  Version 1.0')
        c.drawRightString(w-50,36,f'Page {doc.page}')
    for filename, (title, pages) in POLICIES.items():
        story = []
        for i, (heading, paragraphs) in enumerate(pages):
            if i: story.append(PageBreak())
            story.append(Paragraph(escape(title), styles['PolicyTitle']))
            story.append(Paragraph(escape(heading), styles['PolicySection']))
            for paragraph in paragraphs:
                story.append(Paragraph(escape(paragraph), styles['PolicyBody']))
        doc = SimpleDocTemplate(str(directory / filename), pagesize=A4, leftMargin=50, rightMargin=50, topMargin=82, bottomMargin=72, title=title, author='Meridian Demo Systems (fictional)')
        doc.build(story, onFirstPage=footer, onLaterPages=footer, canvasmaker=StableCanvas)
        print(directory / filename)

if __name__ == '__main__':
    generate_policies()
