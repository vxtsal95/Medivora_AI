from pathlib import Path
import re
ROOT=Path(__file__).resolve().parents[1]
main=ROOT/'app/main.py'; ui=ROOT/'static/index.html'
a=main.read_text(encoding='utf-8'); b=ui.read_text(encoding='utf-8')
route='''
# Local STT integration
from fastapi import Request as VoiceRequest
from starlette.concurrency import run_in_threadpool
from app.voice_stt import transcribe_bytes

@app.post('/transcribe')
async def transcribe_audio(request: VoiceRequest, authorization: str = Depends(get_authorization)):
    patient(authorization)
    audio = bytearray()
    async for chunk in request.stream():
        audio.extend(chunk)
        if len(audio) > 8*1024*1024:
            raise HTTPException(status_code=413, detail='Audio too large')
    try:
        result = await run_in_threadpool(transcribe_bytes, bytes(audio))
    except Exception:
        raise HTTPException(status_code=503, detail='Local transcription unavailable. If urgent, seek immediate medical help.')
    if not result['transcript']:
        raise HTTPException(status_code=422, detail='No speech detected. If urgent, seek immediate medical help.')
    return result
'''
js='''let localRecorder=null;
async function listen(){
    if(localRecorder && localRecorder.state==='recording'){localRecorder.stop();return;}
    if(!token){message('voiceStatus','Create a profile first.',true);return;}
    let stream;
    try{
        stream=await navigator.mediaDevices.getUserMedia({audio:true});
        const recorder=new MediaRecorder(stream);localRecorder=recorder;
        const parts=[]; recorder.ondataavailable=e=>parts.push(e.data);
        recorder.onstop=async()=>{
            stream.getTracks().forEach(t=>t.stop());
            try{
                message('voiceStatus','Transcribing locally…');
                const r=await fetch('/transcribe',{method:'POST',headers:{Authorization:'Bearer '+token},body:new Blob(parts,{type:recorder.mimeType})});
                const data=await r.json();if(!r.ok)throw Error(data.detail||'Transcription failed');
                $('question').value=data.transcript;voice=true;message('voiceStatus','Transcript captured');await ask();
            }catch(e){message('voiceStatus',e.message+' If urgent, seek immediate medical help.',true);}
        };
        recorder.start();message('voiceStatus','Recording: click microphone again to stop.');
        setTimeout(()=>{if(recorder.state==='recording')recorder.stop();},20000);
    }catch(e){if(stream)stream.getTracks().forEach(t=>t.stop());message('voiceStatus',e.message,true);}
}
'''
if "@app.post('/transcribe')" in a or '@app.post("/transcribe")' in a: raise SystemExit('Existing /transcribe route: review manually; no changes made.')
if not all(s in a for s in ['def patient(', 'def get_authorization(', 'app = FastAPI']): raise SystemExit('Backend mismatch; no changes made.')
b2,n=re.subn(r'function listen\(\)\{.*?\n\}(?=\s*async function speak\()',lambda _:js,b,flags=re.S)
if n!=1: raise SystemExit('Frontend mismatch; no changes made.')
for p in (main,ui):
    backup=p.with_suffix(p.suffix+'.voice-backup');
    if backup.exists(): raise SystemExit('Backup exists; review before installing.')
for p in (main,ui): p.with_suffix(p.suffix+'.voice-backup').write_bytes(p.read_bytes())
main.write_text(a+'\n'+route,encoding='utf-8');ui.write_text(b2,encoding='utf-8')
print('Local STT installed. Restart server; backups saved.')
