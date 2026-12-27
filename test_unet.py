from unet_functions import *

model_name = join('models', 'model_trained')   # model produced by train_unet.py
model = pickle.load(open(model_name+'.sav','rb'))

x_max = 20
x_min = -20
y_max = np.pi
y_min = - np.pi

path_test = join('simulated_data', 'test')
tests = [ft for ft in listdir(path_test) if isfile(join(path_test, ft))]
tests = natsorted(tests)

Lz = 500
N_tests = len(tests)
rmse_nn = np.zeros((N_tests,Lz))
rmse_std = np.zeros((N_tests,Lz))

pred_a0 = np.zeros((N_tests,Lz))
stand_a0 = np.zeros((N_tests,Lz))
ideal_a0 = np.zeros((N_tests,Lz))

signal_length = 500

angle_abserr_nn = np.zeros((N_tests, Lz, 500))
angle_abserr_std = np.zeros((N_tests, Lz, 500))


error_fit_nn = np.zeros((N_tests, 500))
error_fit_std = np.zeros((N_tests, 500))

t_small = np.arange(0,0.1,0.1/500)
f = np.fft.fftfreq(500,d=0.1/500)

# signal_length = 500

# angle_abserr_nn = np.zeros((N_tests, Lz, 506))
# angle_abserr_std = np.zeros((N_tests, Lz, 506))


# error_fit_nn = np.zeros((N_tests, 506))
# error_fit_std = np.zeros((N_tests, 506))

# t_small = np.arange(0,0.1-0.1/506,0.1/506)
# f = np.fft.fftfreq(506,d=0.1/506)

for k,test in enumerate(tests):
    x_test, y_test, y_std = processFile_std(join(path_test,test))

    y_std = np.angle(y_std)
    
    model.eval()
    
    # for i in range(6):
    #     x_test = np.insert(x_test, 500,0,axis=2)
    #     y_test = np.insert(y_test, 500,0,axis=1)
    #     y_std = np.insert(y_std, 500,0,axis=1)
    
    x_test = (x_test - x_min)/(x_max - x_min)
    
    X_test = torch.tensor(x_test)
    Y_pred = model(X_test.float())
    y_pred = Y_pred.detach().numpy()
    
    y_pred = y_pred*(y_max - y_min) + y_min
    
    y_pred = np.reshape(y_pred,(500,500))
    # y_pred = np.reshape(y_pred,(500,506))
    
    rmse_nn[k,:] = np.sqrt(np.mean(abs(y_pred - y_test)**2, axis=1))
    rmse_std[k,:] = np.sqrt(np.mean(abs(y_std - y_test)**2, axis=1))
    
    
    ANGLE_nn = abs(np.fft.fft(y_pred,signal_length))/signal_length
    ANGLE_std = abs(np.fft.fft(y_std,signal_length))/signal_length
    ANGLE_ideal = abs(np.fft.fft(y_test,signal_length))/signal_length
    # amplitudes
    ideal_a0[k,:] = np.max(ANGLE_ideal[:,range(int(signal_length/2))],axis=1)
    true_max_position = np.argmax(ANGLE_ideal[:,range(int(signal_length/2))],axis=1)
    
    for i in range(500):
        pred_a0[k,i] = ANGLE_nn[i,true_max_position[i]]
        stand_a0[k,i] = ANGLE_std[i,true_max_position[i]]
        fit_nn = pred_a0[k,i]*np.sin(2*np.pi*f[true_max_position[i]]*t_small)
        fit_std = stand_a0[k,i]*np.sin(2*np.pi*f[true_max_position[i]]*t_small)
        error_fit_nn[k,i] = np.mean(abs(fit_nn - 0.5*y_pred[i,:]))
        error_fit_std[k,i] = np.mean(abs(fit_std - 0.5*y_std[i,:]))
    
    pos=256
    fig = plt.figure()
    fig.set_size_inches(32, 18)
    plt.plot(y_test[pos,:],label='Ideal case')
    plt.plot(y_std[pos,:],label='Standard method')
    plt.plot(y_pred[pos,:],label='Neural network')
    plt.title(test)
    plt.legend(['Ideal perturbation',
                ('Standard approach, $\\mathrm{rmse}_{std}=%.4f \u03C0$' % (rmse_std[k,pos]/np.pi, )),
                ('Neural network, $\\mathrm{rmse}_{nn}=%.4f \u03C0$' % (rmse_nn[k,pos]/np.pi,))])
    
    fig.canvas.manager.set_window_title((test[:-2]+'_phase'))
    
    Path(model_name).mkdir(parents=True, exist_ok=True)

    plt.savefig(join(model_name, test[:-2]+'.png'))
    
    angle_abserr_nn[k,:,:] = y_pred - y_test
    angle_abserr_std[k,:,:] = y_std - y_test