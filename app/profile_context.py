"""Local-only educational personalization; never send profile fields to LLM."""
import re

REVISION = 'local-profile-v1'

def contextualize(result, profile, question, consent):
    if consent is not True or result.get('status') != 'educational':
        return result
    q = question.lower()
    notes = []
    # Mention only relevant stored fields, without interpreting their values.
    if re.search(r'\b(blood pressure|hypertension|heart disease|stroke)\b', q):
        bp = profile.get('trestbps')
        if type(bp) in (int, float) and 50 <= bp <= 300:
            notes.append(f'Your saved systolic blood pressure is {bp:g} mmHg. Ask a clinician how it relates to this topic.')
    if re.search(r'\b(cholesterol|heart disease|stroke)\b', q):
        chol = profile.get('chol')
        if type(chol) in (int, float) and 50 <= chol <= 800:
            notes.append(f'Your saved cholesterol is {chol:g} mg/dL. A clinician can interpret this in context.')
    if re.search(r'\b(diabetes|obesity|heart disease|stroke|hypertension)\b', q):
        age = profile.get('age')
        if type(age) is int and 18 <= age <= 120:
            notes.append(f'Your saved age is {age} years. Ask your clinician which information is relevant to your age group.')
    if not notes:
        return {**result, 'personalized': False}
    return {**result, 'personalized': True, 'answer': result['answer'] + '\n\nYour saved profile (local context, not medical evidence):\n' + '\n'.join(notes) + '\nThese values are self-reported; this is not a diagnosis or risk assessment.'}
