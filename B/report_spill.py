from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import simpleSplit
from reportlab.lib.colors import HexColor
import csv,pypdfium2 as pdf
from PIL import Image
D=Path(__file__).resolve().parent
O=D/'output/pdf'
O.mkdir(parents=True,exist_ok=True)
def load(n):
    with (D/(n+'_spill.csv')).open() as f:return {(r['control'],r['reference']):r for r in csv.DictReader(f)}
A,B=load('NS'),load('Brown')
navy='#18324A'
green='#006D62'
gray='#485D6F'
rust='#AE472B'
def text(x,y,s,size=11,b=False,color=navy):
    face='Helvetica-Bold' if b else 'Helvetica'
    assert x+c.stringWidth(s,face,size)<W-12,(x,s)
    c.setFillColor(HexColor(color));c.setFont(face,size);c.drawString(x,H-y,s)
def para(y,s,size=11):
    for line in simpleSplit(s,'Helvetica',size,W-104):
        text(52,y,line,size,color=gray);y+=size*1.4
    return y
def page(i,title):
    text(52,42,'PROJECT B     /     COMPUTATIONAL PSYCHOLINGUISTICS',9,True,green)
    text(W-100,42,'0'+str(i),10,True)
    text(52,91,title,23,True)
def table(y,labels,values,xs,dy=24,sz=10):
    for j,row in enumerate([labels]+values):
        for x,s in zip(xs,row):text(x,y+j*dy,s,sz,j==0,green if j==0 else navy)
def result(data,key,ref='w4'):
    r=data[key,ref]
    return '%+.2f  [%+.2f, %+.2f]'%tuple(float(r[k]) for k in ['gain','low','high'])
def start(name,w,h):
    global W,H,c,file
    W,H=w,h
    file=O/name
    c=Canvas(str(file),pagesize=(w,h))
    c.setTitle(name[:-4].replace('-',' '))
def finish():
    c.save()
    doc=pdf.PdfDocument(file)
    imgs=[p.render(scale=0.48).to_pil().convert('RGB') for p in doc]
    w,h=imgs[0].size
    img=Image.new('RGB',(w*len(imgs),h),'white')
    for i,p in enumerate(imgs):img.paste(p,(w*i,0))
    img.save(D/(file.stem+'-proof.png'))
start('Reading-time-and-spillover.pdf',595,842)
page(1,'Does local attention predict reading time?')
para(124,'Across two self-paced reading corpora, the apparent benefit of local attention shrank after we controlled for the preceding word. The independent Brown analysis found no clear gain over either a four-word window or unmodified attention.',12)
text(52,207,'What changes when we add previous words?',16,True)
para(232,'Each entry gives the percentage reduction in held-out mean squared error relative to a four-word window, with a 95% interval. Positive values favor local attention. The samples stay fixed across rows.')
labels=['Current word only','Previous length only','Previous frequency only','Previous punctuation only','Previous surprisal only','All three lexical features','All features, one lag','All features, two lags','All features, three lags']
keys=['none','length','freq','punct','zero','lexical','lag1','lag2','lag3']
table(302,['Additional controls','Natural Stories','Brown'],[[l,result(A,k),result(B,k)] for l,k in zip(labels,keys)],[52,239,393],24)
text(52,567,'The strongest single control differed by corpus',15,True)
para(594,'In Natural Stories, adding a punctuation flag for the preceding word reduced the gain from 1.55% to 0.25%. In Brown, frequency alone reduced it from 0.56% to -0.03%. These predictors overlap. Their individual changes cannot be added or interpreted as causal effects.')
text(52,681,'Comparison with intact context',15,True)
para(708,'With one shared lag, the gain over unmodified attention was -0.20% in Natural Stories (95% interval -0.77 to +0.36) and -0.43% in Brown (-1.18 to +0.36). Both intervals include zero. Neither comparison establishes equivalence.')
text(52,807,'17 December 2026     /     Exploratory analysis of two public data releases',9,False,gray)
c.showPage()
page(2,'Design and participant-level checks')
para(123,'We held out each passage in turn. The outcome was the mean log reading time per word. Every model included current length, a frequency measure, punctuation, passage position and one GPT-2 Small surprisal score. Each lag added the same lexical controls and unmodified surprisal to all models. We required three valid prior observations within each passage for every comparison.')
table(225,['Corpus','Passages','Readers','Items','Trials'],[['Natural Stories','10','180','10,096','835,338'],['Brown','13','35','7,032','133,005']],[52,200,290,365,455])
para(310,'The local model subtracts a word-distance penalty from every permitted attention logit. We kept up to 32 previous words and used the four-word calibration from Project B. This preserves the input sequence. The slope sets a preference for nearby words, without imposing a four-word capacity.')
text(52,393,'Mixed models favored intact context after adjustment',15,True)
para(419,'We estimated Gaussian models of individual log times by maximum likelihood, with crossed random intercepts for reader and word position. Below, positive AIC differences favor unmodified attention over local attention. These are in-sample comparisons with equal parameter counts.')
table(494,['AIC of local minus unmodified','No lag','One lag','Three lags'],[['Natural Stories','-118.35','+19.51','+31.09'],['Brown','-38.21','+7.63','+10.96']],[52,268,345,435])
para(581,'Brown uses the released unigram surprisal as a frequency proxy and a 100 to 3,000 ms filter. We combined the published splits and formed new folds by document. Natural Stories uses Google Books counts. Tokenization and numerical precision also vary across analyses.')
para(661,'Intervals resample paired passage errors 10,000 times with fixed predictions. Few independent passages, repeated readers, unmodeled random slopes and exploratory comparisons limit generalization. The results cannot identify a biological forgetting mechanism.')
for j,(s,url) in enumerate([('Futrell et al. (2021)  /  Natural Stories, corrected release','https://github.com/languageMIT/naturalstories/tree/4700daad696e942f5aba23c957a7423d0de66612'),('Brown self-paced reading  /  Shain et al. release, OSF project 6wvqe','https://osf.io/6wvqe/'),('De Varda and Marelli (2024)  /  Locally biased transformers','https://aclanthology.org/2024.cmcl-1.3/')]):
    y=758+j*19
    text(52,y,s,9,False,green);c.linkURL(url,(52,H-y-2,490,H-y+10))
c.showPage()
finish()
