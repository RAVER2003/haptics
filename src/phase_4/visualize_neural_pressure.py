"""View saved test predictions against SOFA; no training or simulation required."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/geometry_dataset/batch/test_pressure.npz'
OUT = ROOT / 'models/phase_4'


def load_results():
    with np.load(DATA, allow_pickle=False) as f:
        reference = {k: f[k] for k in f.files}
    with np.load(OUT / 'patch_pressure_test_predictions.npz', allow_pickle=False) as f:
        prediction = {k: f[k] for k in f.files}
    for key in ('shape_id', 'setup', 'depth_mm'):
        if not np.array_equal(reference[key], prediction[key]):
            raise ValueError(f'Saved predictions do not match test data: {key}.')
    if prediction['pressure_pa'].shape != reference['pressure_pa'].shape:
        raise ValueError('Pressure map dimensions differ.')
    if not np.isfinite(prediction['pressure_pa']).all():
        raise ValueError('Predictions contain nonfinite pressure values.')
    areas = reference['reference_areas_m2']
    np.testing.assert_allclose(prediction['vertical_traction_pa'] @ areas,
                               prediction['vertical_force_n'], rtol=1e-8, atol=1e-12)
    errors = 100*np.sqrt(np.sum(areas*(prediction['pressure_pa']-reference['pressure_pa'])**2,axis=1)
                        /np.sum(areas*reference['pressure_pa']**2,axis=1))
    return reference, prediction, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-show', action='store_true', help='Save example figures without opening a window.')
    args = parser.parse_args()
    d, p, errors = load_results()
    cases = sorted(set(zip(d['shape_id'].tolist(), d['setup'].tolist())))
    rows = [np.array(sorted(np.flatnonzero((d['shape_id']==shape)&(d['setup']==setup)),
                           key=lambda i: d['depth_mm'][i])) for shape,setup in cases]
    worst = int(np.argmax(errors))
    initial_case = next(k for k,indices in enumerate(rows) if worst in indices)
    state = {'case': initial_case}
    xy = d['pad_xy_m']*1000
    grid_shape = xy.shape[:2]
    transpose = abs(xy[1,0,0]-xy[0,0,0]) > abs(xy[0,1,0]-xy[0,0,0])
    extent = [xy[:,:,0].min(),xy[:,:,0].max(),xy[:,:,1].min(),xy[:,:,1].max()]
    fig = plt.figure(figsize=(15,8))
    axes = [fig.add_axes([.055+i*.245,.43,.205,.43]) for i in range(3)]
    images = []
    for ax,title in zip(axes,['SOFA pressure','Neural-network pressure','Prediction minus SOFA']):
        im = ax.imshow(np.zeros(grid_shape),origin='lower',extent=extent,
                       cmap='coolwarm' if len(images)==2 else 'viridis', interpolation='nearest')
        ax.set(title=title,xlabel='Reference x (mm)')
        if not images:
            ax.set_ylabel('Reference y (mm)')
        fig.colorbar(im,ax=ax,fraction=.046,pad=.04,label='kPa')
        images.append(im)
    force_ax = fig.add_axes([.075,.13,.43,.21])
    force_ax.set(xlabel='Pressing depth (mm)',ylabel='Vertical force (mN)')
    reference_line, = force_ax.plot([],[],'o-',label='SOFA')
    predicted_line, = force_ax.plot([],[],'s--',label='Neural network')
    marker = force_ax.axvline(0,color='gray',linestyle=':')
    force_ax.legend(fontsize=9)
    force_ax.grid(alpha=.25)
    info = fig.text(.55,.25,'',fontsize=11,va='center')
    fig.text(.055,.94,'Saved test predictions: fixed grid and material',fontsize=16)
    title = fig.text(.055,.895,'',fontsize=11)
    radio_ax = fig.add_axes([.795,.40,.20,.45])
    labels = [f'{shape.removeprefix("test_")} | {setup}' for shape,setup in cases]
    radio = RadioButtons(radio_ax,labels,active=initial_case)
    for label in radio.labels:
        label.set_fontsize(8)
    slider = Slider(fig.add_axes([.13,.045,.60,.025]),'Depth step',0,
                    max(len(r) for r in rows)-1,valinit=0,valstep=1)
    button = Button(fig.add_axes([.81,.25,.15,.05]),'Worst test frame')

    def draw(step):
        case = state['case']
        indices = rows[case]
        index = indices[min(int(step),len(indices)-1)]
        ref, pred = d['pressure_pa'][index]/1000, p['pressure_pa'][index]/1000
        # Keep limits fixed across depths within each selected trajectory.
        limit = max(d['pressure_pa'][indices].max(),p['pressure_pa'][indices].max())/1000
        difference_limit = max(np.abs(p['pressure_pa'][indices]-d['pressure_pa'][indices]).max()/1000,1e-9)
        for im,values in zip(images,[ref,pred,pred-ref]):
            grid = values.reshape(grid_shape)
            im.set_data(grid.T if transpose else grid)
        for im in images[:2]:
            im.set_clim(0,max(limit,1e-9))
        images[2].set_clim(-difference_limit,difference_limit)
        depths = d['depth_mm'][indices]
        reference_line.set_data(depths,d['vertical_force_n'][indices]*1000)
        predicted_line.set_data(depths,p['vertical_force_n'][indices]*1000)
        marker.set_xdata([d['depth_mm'][index]]*2)
        force_ax.relim(); force_ax.autoscale_view()
        title.set_text(f'{cases[case][0]} | {cases[case][1]} | depth {d["depth_mm"][index]:.3f} mm')
        info.set_text(f'Frame pressure error: {errors[index]:.2f}%\n'
                      f'SOFA force: {d["vertical_force_n"][index]*1000:.3f} mN\n'
                      f'Predicted force: {p["vertical_force_n"][index]*1000:.3f} mN\n\n'
                      'Maps use the undeformed reference grid.\nThese are contact pressures, not displacement.')
        fig.canvas.draw_idle()

    def select(label):
        state['case'] = labels.index(label)
        draw(slider.val)

    def show_index(index):
        case = next(k for k,indices in enumerate(rows) if index in indices)
        radio.set_active(case)
        slider.set_val(int(np.flatnonzero(rows[case]==index)[0]))
        draw(slider.val)

    slider.on_changed(draw)
    radio.on_clicked(select)
    button.on_clicked(lambda event: show_index(worst))
    OUT.mkdir(parents=True,exist_ok=True)
    examples = {'worst':worst,'typical':int(np.argsort(errors)[len(errors)//2])}
    for setup in ('shaped-rigid','shaped-soft'):
        candidates = np.flatnonzero((d['family']=='two_bumps')&(d['setup']==setup))
        if len(candidates):
            examples[f'two_bumps_{setup}'] = int(candidates[np.argmax(d['depth_mm'][candidates])])
    for name,index in examples.items():
        show_index(index)
        path = OUT/f'neural_pressure_{name}.png'
        fig.savefig(path,dpi=150)
        print(f'Saved {path}')
    show_index(worst)
    print(f'Worst frame: {d["shape_id"][worst]}, {d["setup"][worst]}, '
          f'depth {d["depth_mm"][worst]:.3f} mm; error {errors[worst]:.2f}%')
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == '__main__':
    main()
