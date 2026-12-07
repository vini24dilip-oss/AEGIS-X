

import os
import numpy as np
import plotly.graph_objects as go
import heapq

# ==========================================
# AEGIS-X | 3D SEARCH AND RESCUE DIGITAL TWIN
# ==========================================

# 1. ENVIRONMENT
environment = np.zeros((20, 20), dtype=int)

# Obstacles
environment[4:8, 5] = 1
environment[10:15, 12] = 1
environment[3, 13:17] = 1
environment[15:18, 4:7] = 1

# Hazard zones
environment[7, 10:14] = 2
environment[14, 3:7] = 2
environment[2:5, 17] = 2

rows, cols = environment.shape
start = (0, 0)
goal = (19, 19)

# 2. A* PATHFINDING
def find_route(grid, start, goal):
    queue = [(0, start)]
    costs = {start: 0}
    previous = {}

    while queue:
        _, current = heapq.heappop(queue)

        if current == goal:
            route = [current]
            while current in previous:
                current = previous[current]
                route.append(current)
            return route[::-1]

        r, c = current

        for dr, dc in [(1,0), (-1,0), (0,1), (0,-1)]:
            nr, nc = r + dr, c + dc

            if not (0 <= nr < rows and 0 <= nc < cols):
                continue

            if grid[nr, nc] == 1:
                continue

            step = 5 if grid[nr, nc] == 2 else 1
            new_cost = costs[current] + step
            cell = (nr, nc)

            if new_cost < costs.get(cell, float("inf")):
                costs[cell] = new_cost
                previous[cell] = current
                heuristic = abs(goal[0]-nr) + abs(goal[1]-nc)
                heapq.heappush(queue, (new_cost + heuristic, cell))

    return None

path = find_route(environment, start, goal)

if path is None:
    raise ValueError("No route found")
if len(path) < 2 or path[0] != start or path[-1] != goal:
    raise ValueError("Route endpoints or length are invalid")
if any(environment[r, c] == 1 for r, c in path):
    raise ValueError("Route intersects an obstacle")
if any(abs(path[i][0]-path[i-1][0]) + abs(path[i][1]-path[i-1][1]) != 1 for i in range(1, len(path))):
    raise ValueError("Route contains a discontinuous waypoint transition")
print("Route generated:", len(path), "positions")
print("Route integrity checks: PASS")

# 3. TERRAIN
Y, X = np.mgrid[0:rows, 0:cols]

Z = (
    0.45 * np.sin(X / 2.8)
    + 0.38 * np.cos(Y / 3.2)
    + 0.18 * np.sin((X + Y) / 1.8)
)

fig = go.Figure()

# Terrain surface
fig.add_trace(go.Surface(
    x=X, y=Y, z=Z,
    colorscale=[
        [0, "#26343a"],
        [0.5, "#607f78"],
        [1, "#b2c3ad"]
    ],
    showscale=False,
    opacity=0.9,
    name="Terrain"
))

# 4. OBSTACLES
oy, ox = np.where(environment == 1)

fig.add_trace(go.Scatter3d(
    x=ox,
    y=oy,
    z=Z[oy, ox] + 0.4,
    mode="markers",
    marker=dict(
        size=10,
        color="#a5b2c5",
        symbol="square"
    ),
    name="Obstacles"
))

# 5. HAZARDS
hy, hx = np.where(environment == 2)

fig.add_trace(go.Scatter3d(
    x=hx,
    y=hy,
    z=Z[hy, hx] + 0.5,
    mode="markers",
    marker=dict(
        size=12,
        color="#c17b62",
        symbol="diamond"
    ),
    name="Hazards"
))

# 6. PLANNED ROUTE
px = [p[1] for p in path]
py = [p[0] for p in path]
pz = [Z[p[0], p[1]] + 0.3 for p in path]

fig.add_trace(go.Scatter3d(
    x=px,
    y=py,
    z=pz,
    mode="lines",
    line=dict(
        color="#9bb7a4",
        width=8
    ),
    name="A* Route"
))

# 7. ROBOT
fig.add_trace(go.Scatter3d(
    x=[start[1]],
    y=[start[0]],
    z=[Z[start[0], start[1]] + 0.8],
    mode="markers+text",
    marker=dict(
        size=14,
        color="#d5dfbd",
        symbol="diamond"
    ),
    text=["AEGIS-X"],
    textposition="top center",
    name="Rescue Robot"
))

# 8. RESCUE TARGET
fig.add_trace(go.Scatter3d(
    x=[goal[1]],
    y=[goal[0]],
    z=[Z[goal[0], goal[1]] + 0.8],
    mode="markers+text",
    marker=dict(
        size=16,
        color="#e0bd78",
        symbol="diamond"
    ),
    text=["RESCUE TARGET"],
    textposition="top center",
    name="Target"
))

# 9. ILLUSTRATIVE SENSOR COVERAGE
theta = np.linspace(0, 2*np.pi, 100)
radius = 3

sx = start[1] + radius * np.cos(theta)
sy = start[0] + radius * np.sin(theta)

sz = [
    Z[
        np.clip(round(y), 0, rows-1),
        np.clip(round(x), 0, cols-1)
    ] + 0.4
    for x, y in zip(sx, sy)
]

fig.add_trace(go.Scatter3d(
    x=sx,
    y=sy,
    z=sz,
    mode="lines",
    line=dict(
        color="#d5dfbd",
        width=4,
        dash="dash"
    ),
    name="Illustrative Sensor Range"
))

# 10. FINAL DISPLAY
fig.update_layout(
    title="AEGIS-X  /  SEARCH AND RESCUE DIGITAL TWIN",
    template="plotly_dark",
    height=720,
    paper_bgcolor="#182329",
    margin=dict(l=0, r=0, t=60, b=0),
    scene=dict(
        bgcolor="#182329",
        xaxis_title="GRID X",
        yaxis_title="GRID Y",
        zaxis_title="ELEVATION",
        aspectratio=dict(x=1, y=1, z=0.5),
        camera=dict(
            eye=dict(x=1.6, y=1.6, z=1.2)
        )
    )
)



print("AEGIS-X environment loaded successfully.")
print("Route positions:", len(path))
print("Obstacle cells:", len(ox))
print("Hazard cells:", len(hx))



# ==============================================
# AEGIS-X | AUTONOMOUS SEARCH & RESCUE CONTROL
# Animated mission simulation + human-in-the-loop
# ==============================================
import gradio as gr
import plotly.graph_objects as go
import numpy as np
import copy

BASE_FIG = copy.deepcopy(fig)
ROUTE = list(path)
TERRAIN = Z.copy()
GATE = max(2, int(len(ROUTE) * 0.62))

CSS = r"""
:root { --field-bg:#182329; --field-panel:#202e34; --field-line:#35464c; --field-text:#e4e9e6; --field-muted:#a1b0ad; }
.gradio-container { max-width:1600px !important; background:var(--field-bg) !important; color:var(--field-text) !important; font-family:Inter,"Segoe UI",Arial,sans-serif !important; }
#topbar { border-bottom:1px solid var(--field-line); padding:20px 4px 17px; margin-bottom:16px; }
#brand { font-family:"IBM Plex Mono",Consolas,monospace; letter-spacing:.13em; font-size:11px; color:#a9c1b0; }
#headline { font-size:27px; font-weight:600; letter-spacing:-.025em; margin:7px 0 4px; color:#edf1ee; }
#subhead { color:var(--field-muted); font-size:13px; }
.panel { background:var(--field-panel); border:1px solid var(--field-line); border-radius:4px; padding:16px; }
.panel-title { font-family:"IBM Plex Mono",Consolas,monospace; font-size:10px; letter-spacing:.12em; color:#afc4b5; text-transform:uppercase; border-bottom:1px solid var(--field-line); padding-bottom:9px; margin-bottom:12px; }
button { border-radius:3px !important; font-family:"IBM Plex Mono",Consolas,monospace !important; letter-spacing:.035em !important; font-size:11px !important; }
.primary { background:#526f63 !important; border:1px solid #789282 !important; }
input,textarea { font-family:"IBM Plex Mono",Consolas,monospace !important; }
label,.wrap .label { color:#c0cbc6 !important; font-size:12px !important; }
#eventlog textarea { background:#182329 !important; color:#c0d0c6 !important; font-size:11px !important; line-height:1.65 !important; }
footer { display:none !important; }
"""


def fresh_state():
    return {"initialized":False,"paused":False,"decision":"PENDING","decision_time":None,
            "events":[],"notice":"Awaiting mission initialisation","battery":100,
            "last_t":-1,"time":0,"checkpoint":GATE}

def add_event(state, msg):
    if msg not in state['events']:
        state['events'].append(msg)

def scene_at(t, state):
    scene = copy.deepcopy(BASE_FIG)
    progress = min(max(0.0, float(t) / 20.0), 1.0) * (len(ROUTE)-1)
    if state['paused']:
        progress = float(state.get('frozen_progress', progress))
    if state['decision'] not in ('APPROVED', 'AUTONOMOUS'):
        progress = min(progress, float(state['checkpoint']))
    if state['decision'] == 'REJECTED':
        progress = min(progress, float(state['checkpoint']))
    idx = min(int(progress), len(ROUTE)-1)
    frac = progress - idx if idx < len(ROUTE)-1 else 0.0
    y0,x0 = ROUTE[idx]
    y1,x1 = ROUTE[min(idx+1,len(ROUTE)-1)]
    x = float(x0) + (float(x1)-float(x0))*frac
    y = float(y0) + (float(y1)-float(y0))*frac
    zi = float(TERRAIN[y0,x0]) + (float(TERRAIN[y1,x1])-float(TERRAIN[y0,x0]))*frac
    z = zi + 0.8
    # Trace 4 is the robot marker; trace 6 is the sensor footprint.
    scene.data[4].x=[x]; scene.data[4].y=[y]; scene.data[4].z=[z]
    theta=np.linspace(0,2*np.pi,80)
    sx=x+2.6*np.cos(theta); sy=y+2.6*np.sin(theta)
    sz=[TERRAIN[np.clip(round(yy),0,19),np.clip(round(xx),0,19)]+0.42 for xx,yy in zip(sx,sy)]
    scene.data[6].x=sx; scene.data[6].y=sy; scene.data[6].z=sz
    scene.update_layout(title=dict(text=f'FIELD MODEL  /  SIMULATION TIME  T+{int(t):02d}',font=dict(size=13,color='#c9d4d9',family='IBM Plex Mono')),height=620,
        paper_bgcolor='#111b23',plot_bgcolor='#111b23',font=dict(family='DM Sans',color='#c9d4d9'),
        margin=dict(l=0,r=0,t=48,b=0),legend=dict(bgcolor='rgba(17,27,35,.75)',font=dict(size=10)))
    scene.update_scenes(bgcolor='#111b23',xaxis=dict(title='EASTING',gridcolor='#263540',zerolinecolor='#263540'),
        yaxis=dict(title='NORTHING',gridcolor='#263540',zerolinecolor='#263540'),
        zaxis=dict(title='ELEVATION',gridcolor='#263540',zerolinecolor='#263540'),
        aspectratio=dict(x=1,y=1,z=.42),camera=dict(eye=dict(x=1.55,y=1.55,z=1.05)))
    return scene, idx

def render(t, outage_start, outage_end, confidence, consequence, state):
    state=copy.deepcopy(state or fresh_state()); t=float(t)
    outage_start=int(outage_start); outage_end=max(int(outage_end),outage_start+1)
    if not state['initialized']:
        return BASE_FIG, '### SYSTEM STANDBY\nInitialise the mission to begin the simulation.', 'No mission events recorded.', state
    connected=not(outage_start <= t < outage_end)
    delivered = (outage_start > 0) or (t >= outage_end)
    risk=(1-float(confidence))*float(consequence)
    authority='HUMAN OVERSIGHT' if consequence>=.80 or risk>=.20 else ('SHARED AUTONOMY' if risk>=.10 else 'AUTONOMOUS')
    if t>=3: add_event(state,'T+03  /  Environmental mapping complete')
    if t>=4: add_event(state,'T+04  /  Area monitoring complete')
    if outage_start==0 and t>=outage_end:
        add_event(state,f'T+{outage_end:02d}  /  Communications restored')
        add_event(state,f'T+{outage_end:02d}  /  Queued approval request delivered')
    if state['decision']=='APPROVED': add_event(state,f"T+{state['decision_time']:02d}  /  Operator approval received")
    if state['decision']=='REJECTED': add_event(state,f"T+{state['decision_time']:02d}  /  Operator veto recorded")
    if t>=state['checkpoint']*20/max(1,len(ROUTE)-1) and state['decision']=='PENDING':
        add_event(state,'  --  /  High-consequence segment held at safety gate')
    critical={'PENDING':'AWAITING OPERATOR','APPROVED':'APPROVED / RELEASED','AUTONOMOUS':'AUTONOMOUS RELEASE','REJECTED':'VETOED / HOLD'}[state['decision']]
    if state['decision']=='AUTONOMOUS': delivery='NOT REQUIRED'
    elif not delivered: delivery='QUEUED FOR RECONNECT'
    else: delivery='REQUEST DELIVERED'
    mission_done=state['decision'] in ('APPROVED','AUTONOMOUS') and t>=20
    mission_halted=state['decision']=='REJECTED'
    scene,idx=scene_at(t,state)
    state['battery']=max(0,100-int(t*0.7))
    status=f"""<div class="panel"><div class="panel-title">Mission state</div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:13px">
<div><div style="color:#8fa1ac;font-size:10px;letter-spacing:.1em">MISSION</div><b>{'COMPLETE' if mission_done else ('HALTED' if mission_halted else ('HELD' if t>=20 and state['decision']=='PENDING' else 'ACTIVE'))}</b></div>
<div><div style="color:#8fa1ac;font-size:10px;letter-spacing:.1em">LINK</div><b style="color:{'#79b7ad' if connected else '#d6a36f'}">{'CONNECTED' if connected else 'DISCONNECTED'}</b></div>
<div><div style="color:#8fa1ac;font-size:10px;letter-spacing:.1em">AUTHORITY</div><b>{authority}</b></div>
<div><div style="color:#8fa1ac;font-size:10px;letter-spacing:.1em">HUMAN DECISION</div><b>{critical}</b></div>
<div><div style="color:#8fa1ac;font-size:10px;letter-spacing:.1em">EXPECTED LOSS</div><b>{risk:.3f}</b></div>
<div><div style="color:#8fa1ac;font-size:10px;letter-spacing:.1em">BATTERY EST.</div><b>{state['battery']}%</b></div>
<div><div style="color:#8fa1ac;font-size:10px;letter-spacing:.1em">ROUTE POSITION</div><b>{idx+1} / {len(ROUTE)}</b></div>
<div><div style="color:#8fa1ac;font-size:10px;letter-spacing:.1em">REQUEST STATUS</div><b>{delivery}</b></div></div>
<hr style="border-color:#2b3a46;margin:14px 0"><div class="panel-title">Task execution</div>
<div style="font-size:12px;line-height:1.9">Environmental mapping <span style="float:right">{'COMPLETE' if t>=3 else 'RUNNING'}</span><br>Area monitoring <span style="float:right">{'COMPLETE' if t>=4 else 'RUNNING'}</span><br>High-risk passage <span style="float:right">{critical}</span><br>Independent low-risk work <span style="float:right">CONTINUES</span></div></div>"""
    return scene,status,'\n'.join(state['events']) or 'Mission initialized.',state

def initialise(t,a,b,c,d):
    s=fresh_state(); s['initialized']=True; s['time']=0; t=0
    risk=(1-float(c))*float(d)
    authority='HUMAN OVERSIGHT' if float(d)>=.80 or risk>=.20 else ('SHARED AUTONOMY' if risk>=.10 else 'AUTONOMOUS')
    s['events']=['T+00  /  AEGIS-X mission initialized',f'T+00  /  Risk classification: {authority}']
    if authority=='AUTONOMOUS':
        s['decision']='AUTONOMOUS'; s['decision_time']=0
        s['events'].append('T+00  /  Low-risk route released without operator hold')
    else:
        s['events'].append('T+00  /  Human approval request created')
        if int(a)==0: s['events'].append('T+00  /  Link unavailable; approval request queued')
        else: s['events'].append('T+00  /  Approval request delivered to operator')
    out=render(t,a,b,c,d,s)
    return (*out, int(t))

def update(t,a,b,c,d,s):
    s=copy.deepcopy(s or fresh_state())
    t=float(t)
    s['time']=t
    return (*render(t,a,b,c,d,s), t)

def advance(s,a,b,c,d):
    s=copy.deepcopy(s or fresh_state())
    t=float(s.get('time',0.0))
    if s['initialized'] and not s['paused'] and t < 20:
        t=min(20.0, t + 0.5)
        s['time']=t
    return (*render(t,a,b,c,d,s), t)

def decide(action,t,a,b,c,d,s):
    s=copy.deepcopy(s or fresh_state()); t=int(t); s['time']=t
    connected=not(int(a)<=t<int(b)); delivered=(int(a)>0) or t>=int(b)
    if not s['initialized']: s['notice']='Initialise the mission first.'
    elif not connected or not delivered: s['notice']='Operator decision unavailable until the request is delivered over the link.'
    elif s['decision']!='PENDING': s['notice']='A decision has already been recorded.'
    else:
        s['decision']=action; s['decision_time']=t
        s['notice']='Operator approval recorded.' if action=='APPROVED' else 'Operator veto recorded.'
    return (*render(t,a,b,c,d,s),t)

def pause(t,a,b,c,d,s):
    s=copy.deepcopy(s or fresh_state()); s['time']=float(t)
    if s['initialized'] and not s['paused']:
        raw=min(max(0.0,float(t))/20.0*(len(ROUTE)-1),len(ROUTE)-1)
        s['frozen_progress']=min(raw,float(s['checkpoint'])) if s['decision'] not in ('APPROVED','AUTONOMOUS') else raw
    s['paused']=True
    return (*render(t,a,b,c,d,s),float(t))

def resume(t,a,b,c,d,s):
    s=copy.deepcopy(s or fresh_state()); s['time']=float(t); s['paused']=False
    return (*render(t,a,b,c,d,s),float(t))

with gr.Blocks(theme=gr.themes.Base(),css=CSS,title='AEGIS-X | Mission Control') as demo:
    state=gr.State(fresh_state())
    gr.HTML("<div id='topbar'><div id='brand'>AEGIS-X&nbsp;&nbsp; / &nbsp;&nbsp;FIELD ROBOTICS SYSTEMS</div><div id='headline'>Search &amp; Rescue Mission Control</div><div id='subhead'>Risk-aware autonomy  ·  Shared control  ·  Communication resilience</div></div>")
    with gr.Row(equal_height=True):
        with gr.Column(scale=1,min_width=300):
            gr.HTML("<div class='panel-title'>01 / Decision parameters</div>")
            confidence=gr.Slider(.1,1,value=.70,step=.01,label='Decision confidence')
            consequence=gr.Slider(.1,1,value=.90,step=.01,label='Potential consequence')
            gr.HTML("<div class='panel-title' style='margin-top:16px'>02 / Communications</div>")
            outage_start=gr.Slider(0,15,value=0,step=1,label='Link loss begins  /  T+')
            outage_end=gr.Slider(1,20,value=6,step=1,label='Link restored  /  T+')
            mission_time=gr.Slider(0,20,value=0,step=0.5,label='Simulation timeline  /  T+ (auto-advances)')
            init=gr.Button('INITIALISE MISSION',variant='primary',elem_classes=['primary'])
            gr.HTML("<div class='panel-title' style='margin-top:18px'>03 / Operator intervention</div>")
            with gr.Row():
                approve=gr.Button('APPROVE',variant='primary')
                reject=gr.Button('VETO',variant='stop')
            with gr.Row():
                pause_btn=gr.Button('PAUSE')
                resume_btn=gr.Button('RESUME')
            update_btn=gr.Button('APPLY PARAMETERS')
        with gr.Column(scale=2,min_width=450):
            status=gr.HTML('<div class="panel"><div class="panel-title">Mission state</div>System standby. Initialise mission to begin.</div>')
            plot=gr.Plot(label='3D terrain and route')
    with gr.Row():
        log=gr.Textbox(label='MISSION EVENT RECORD',lines=8,interactive=False,elem_id='eventlog')
    timer=gr.Timer(0.5,active=True)
    inputs=[mission_time,outage_start,outage_end,confidence,consequence]
    outputs=[plot,status,log,state,mission_time]
    init.click(initialise,inputs,outputs)
    update_btn.click(update,inputs+[state],outputs)
    approve.click(lambda t,a,b,c,d,s:decide('APPROVED',t,a,b,c,d,s),inputs+[state],outputs)
    reject.click(lambda t,a,b,c,d,s:decide('REJECTED',t,a,b,c,d,s),inputs+[state],outputs)
    pause_btn.click(pause,inputs+[state],outputs)
    resume_btn.click(resume,inputs+[state],outputs)
    # Do not bind mission_time.change here: timer updates the slider too.
    # A change callback would race the timer and send stale state back to the plot.
    timer.tick(advance,[state,outage_start,outage_end,confidence,consequence],outputs,show_progress='hidden',trigger_mode='once',concurrency_limit=1)

demo.queue()
demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), share=False, debug=False)
