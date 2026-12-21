"""Build MIT App Inventor source from components and native Blockly blocks."""
import xml.etree.ElementTree as ET
from pathlib import Path
import json, zipfile, itertools
out=Path(__file__).resolve().parent
out.mkdir(exist_ok=True)
name='DARTMobileICT'
package='appinventor.ai_dartcs117.'+name
versions={'Form':32,'Label':6,'Button':8,'ImagePicker':6,'Image':8,'TextBox':15,
          'VerticalArrangement':4,'HorizontalArrangement':4,'Web':9,'Notifier':7,'Clock':4}
types={}
ids=itertools.count(101)
navy='&HFF102C43'
teal='&HFF006D64'
paper='&HFFF1F6F7'
white='&HFFFFFFFF'
muted='&HFF405E70'
def component(kind,key,**kw):
    types[key]=kind
    return {'$Name':key,'$Type':kind,'$Version':str(versions[kind]),'Uuid':str(next(ids)),
            **{k:str(v) for k,v in kw.items()}}
def stack(key,children,background=paper,width=-1090):
    c=component('VerticalArrangement',key,Width=width,AlignHorizontal=3,BackgroundColor=background)
    c['$Components']=children
    return c
def label(key,text,size=15,color=navy,bold=False,**kw):
    return component('Label',key,Text=text,FontSize=size,TextColor=color,FontBold=bold,Width=-2,TextAlignment=1,**kw)
def button(key,text,kind='Button',background=teal):
    return component(kind,key,Text=text,FontSize=16,FontBold=True,BackgroundColor=background,TextColor=white,Width=-2,Height=48,Shape=1)
def gap(i):
    return component('Label','Gap'+str(i),Text='',Height=8)
head=stack('Header',[gap(1),label('Brand','DART',24,white,True),label('Tagline','CLOUD INSPECTION     /     CS-117',11,'&HFFB9EDE4'),gap(2)],navy,-2)
body=stack('Body',[
 gap(3),button('Pick','Choose an image','ImagePicker'),
 component('Image','Preview',Width=-2,Height=144,ScalePictureToFit=False),
 label('Prompt','What is in the image?',14,muted,True),
 button('Single','Identify one part',background=navy),
 button('Tray','Count and inspect a tray'),gap(4),
 stack('Results',[label('Result','Choose a picture to start',16,teal,True)],white,-2),
 gap(5),label('Limit','JPG, PNG or WebP under 4 MB. Only submit project images. Images go to Vercel when you tap a check.',12,muted),gap(6)])
screen=component('Form','Screen1',Title='DART',AppName='DART Mobile ICT',TitleVisible=False,ShowStatusBar=True,
    AlignHorizontal=3,BackgroundColor=paper,PrimaryColor=navy,PrimaryColorDark=navy,AccentColor=teal,
    Sizing='Responsive',Scrollable=True,Theme='AppTheme.Light.NoActionBar',ScreenOrientation='portrait')
screen['Uuid']='0'
screen['$Components']=[head,body,component('Notifier','Notice'),
   component('Clock','Watchdog',TimerEnabled=False,TimerAlwaysFires=False,TimerInterval=100000),
   component('Web','Server',Timeout=90000,SaveResponse=False)]
scm='#|\n$JSON\n'+json.dumps({'authURL':['ai2.appinventor.mit.edu'],'YaVersion':'240','Source':'Form','Properties':screen},separators=(',',':'))+'\n|#'
props=f"""main={package}.Screen1
name={name}
assets=../assets
source=../src
build=../build
versioncode=1
versionname=3.0
useslocation=False
aname=DART Mobile ICT
sizing=Responsive
showlistsasjson=True
theme=AppTheme.Light.NoActionBar
primarycolor={navy}
primarycolordark={navy}
accentcolor={teal}
defaultfilescope=App
"""
xml=ET.Element('xml',xmlns='https://developers.google.com/blockly/xml')
def block(t,**mut):
    b=ET.Element('block',type=t,id='dart'+str(next(ids)))
    if mut:ET.SubElement(b,'mutation',**mut)
    return b
def field(b,key,v):
    ET.SubElement(b,'field',name=key).text=v
    return b
def plug(b,key,v):
    ET.SubElement(b,'value',name=key).append(v)
    return b
def text(s):return field(block('text'),'TEXT',s)
def boolean(on):return field(block('logic_boolean'),'BOOL','TRUE' if on else 'FALSE')
def component_block(t,key,**mut):
    b=block(t,component_type=types[key],is_generic='false',instance_name=key,**mut)
    return field(b,'COMPONENT_SELECTOR',key)
def get(k,p):
    return field(component_block('component_set_get',k,set_or_get='get',property_name=p),'PROP',p)
def setp(k,p,v):
    b=field(component_block('component_set_get',k,set_or_get='set',property_name=p),'PROP',p)
    return plug(b,'VALUE',v)
def call(k,method,arg=None):
    b=component_block('component_method',k,method_name=method)
    return b if arg is None else plug(b,'ARG0',arg)
def chain(items):
    for a,b in zip(items,items[1:]):ET.SubElement(a,'next').append(b)
    return items[0]
def event(k,ev,x,y,*actions):
    b=component_block('component_event',k,event_name=ev)
    b.set('x',str(x));b.set('y',str(y))
    ET.SubElement(b,'statement',name='DO').append(chain(actions));xml.append(b)
def param(key):
    b=block('lexical_variable_get')
    ET.SubElement(ET.SubElement(b,'mutation'),'eventparam',name=key)
    return field(b,'VAR',key)
def status(s):return setp('Result','Text',text(s))
def notify(title):
    b=call('Notice','ShowMessageDialog',get('Result','Text'))
    return plug(plug(b,'ARG1',text(title)),'ARG2',text('OK'))
def ready(yes):
    return [setp('Watchdog','TimerEnabled',boolean(not yes))]+[setp(k,'Enabled',boolean(yes)) for k in ('Single','Tray','Pick')]
def number(n):return field(block('math_number'),'NUM',str(n))
def eq(lhs,rhs):
    return plug(plug(field(block('logic_compare'),'OP','EQ'),'A',lhs),'B',rhs)
def branch(condition,left,right):
    b=block('controls_if',**{'else':'1'})
    plug(b,'IF0',condition)
    ET.SubElement(b,'statement',name='DO0').append(chain(left))
    ET.SubElement(b,'statement',name='ELSE').append(chain(right))
    return b
def make_list(*items):
    result=block('lists_create_with',items=str(len(items)))
    for i,item in enumerate(items):
        plug(result,'ADD'+str(i),item)
    return result
def send(mode):
    empty=plug(block('text_isEmpty'),'VALUE',get('Pick','Selection'))
    message='Counting parts...' if mode=='tray' else 'Checking the part...'
    url='https://dart-mobile-ict.vercel.app/api/dart?mode='+mode
    return branch(empty,[status('Choose an image first.'),notify('No image selected')],[
        setp('Server','Url',text(url)),status(message),*ready(False),
        setp('Server','RequestHeaders',make_list(make_list(text('Content-Type'),text('application/octet-stream')))),
        call('Server','PostFile',get('Pick','Selection'))])
def finish():
    return ready(True)
def failure(s):return [*finish(),status(s),notify('Please try again')]
event('Pick','AfterPicking',25,25,setp('Preview','Picture',get('Pick','Selection')),status('Image ready. Choose a check.'))
event('Single','Click',25,260,send('photo'))
event('Tray','Click',25,1080,send('tray'))
event('Server','GotText',1500,25,*finish(),branch(eq(param('responseCode'),number(200)),
      [setp('Result','Text',param('responseContent')),notify('DART result')],
      [branch(eq(param('responseCode'),number(413)),[status('File too large. Choose an image below 4 MB.')],
       [branch(eq(param('responseCode'),number(400)),[status('Choose a JPG, PNG or WebP under 20 megapixels.')],
        [setp('Result','Text',plug(plug(block('text_join',items='2'),'ADD0',text('Server replied with HTTP ')),'ADD1',param('responseCode')))])]),notify('Image check failed')]))
event('Server','TimedOut',1500,980,*failure('No reply. Check your internet connection and try again.'))
event('Watchdog','Timer',1500,1500,*failure('The upload stalled. Choose the file again and retry.'))
event('Screen1','ErrorOccurred',25,1990,*finish(),
      setp('Result','Text',plug(plug(block('text_join',items='2'),'ADD0',text('Could not complete this step. ')),'ADD1',param('message'))),
      notify('Check image access and internet'))
ET.SubElement(xml,'yacodeblocks',**{'ya-version':'240','language-version':'41'})
bky=ET.tostring(xml,encoding='unicode')
file=out/(name+'.aia')
with zipfile.ZipFile(file,'w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('youngandroidproject/project.properties',props)
    path='src/'+package.replace('.','/')+'/Screen1.'
    z.writestr(path+'scm',scm)
    z.writestr(path+'bky',bky)
assert len({b.get('id') for b in xml.iter('block')})==len(list(xml.iter('block')))
print(file,len(types),len(list(xml.iter('block'))))
