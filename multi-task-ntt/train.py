import argparse
import os
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 


# import dataset paths and variables

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Softmax, Dense, Input, BatchNormalization,Add   
from tensorflow.keras.optimizers import Adam
# import custom layers

from utility import  load_dataset_multi_task, load_dataset_single_task, Butterfly,FFTLayer, MODEL_FOLDER  , ButterflyFFT


import tensorflow as tf
import tensorflow.experimental.numpy as tnp


tnp.experimental_enable_numpy_behavior()
seed = 42

tf.random.set_seed(seed)
np.random.seed(seed)


os.environ['PYTHONHASHSEED'] = str(seed)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'




def block_process(x):
    norm_in = BatchNormalization()(x)
    base = Dense(512,activation = 'selu')(norm_in)      
    base = BatchNormalization()(base)
    
    x = Dense(256,activation = 'selu')(base)   
    x = BatchNormalization()(x)
    x = Dense(256,activation = 'selu')(x)        
    x = BatchNormalization()(x)
    x = Dense(128,activation = 'selu')(x)             
    x = BatchNormalization()(x)
    x = Dense(128,activation = 'selu')(x)          
    x = BatchNormalization()(x)
    x = Dense(64,activation = 'selu')(x)         
    Y = BatchNormalization()(x) 
    

    return Y 

def create_model_FFT(test = False,extra = False):

    
    inputs_dict = {}    
    outputs = {} 
    metrics = {}
    delta = 668
    traces_x1  = Input(shape = (delta,) ,name = 'traces_x1')
    inputs_dict['traces_x1'] = traces_x1   
 
    traces_x2  = Input(shape = (delta,) ,name = 'traces_x2')
    inputs_dict['traces_x2'] = traces_x2    
    
    Y1 = block_process(traces_x1)
    Y2 = block_process(traces_x2)
    
    x1_c96 = dense_core(Y1, 1,  128,output_units = 3329)
    x2_c96 = dense_core(Y2, 1,  128,output_units = 3329)  

    Y1 = block_process(traces_x1)
    Y2 = block_process(traces_x2)

    l1_c96 = dense_core(Y1, 1,  128,output_units = 3329)
    l2_c96 = dense_core(Y2, 1,  128,output_units = 3329)
    
 

    Y1 = block_process(traces_x1)
    Y2 = block_process(traces_x2)

    x1_c224 = dense_core(Y1, 1,  128,output_units = 3329)
    x2_c224 = dense_core(Y2, 1,  128,output_units = 3329)


    
    Y1 = block_process(traces_x1)
    Y2 = block_process(traces_x2)


    l1_c224 = dense_core(Y1, 1,  128,output_units = 3329)
    l2_c224 = dense_core(Y2, 1,  128,output_units = 3329)   

    if test:
        outputs['x1-c96'] = x1_c96
        outputs['x1-c224'] = x1_c224
        outputs['x1-l-c96'] = l1_c96
        outputs['x1-l-c224'] = l1_c224

        outputs['x2-c96'] = x2_c96
        outputs['x2-c224'] = x2_c224
        outputs['x2-l-c96'] = l2_c96
        outputs['x2-l-c224'] = l2_c224
    if extra:
        c96 = FFTLayer(name ='b-c{}'.format(96))([x1_c96,x2_c96]) 
        outputs['b-c{}'.format(96)] = c96
        metrics['b-c{}'.format(96)] = 'accuracy'
    
        c224 = FFTLayer(name ='b-c{}'.format(224))([x1_c224,x2_c224]) 
        outputs['b-c{}'.format(224)] = c224
        metrics['b-c{}'.format(224)] = 'accuracy'
    
        l96 = FFTLayer(name ='b-l-c{}'.format(96))([l1_c96,l2_c96]) 
        outputs['b-l-c{}'.format(96)] = l96
        metrics['b-l-c{}'.format(96)] = 'accuracy'
    
        l224 = FFTLayer(name ='b-l-c{}'.format(224))([l1_c224,l2_c224]) 
        outputs['b-l-c{}'.format(224)] = l224
        metrics['b-l-c{}'.format(224)] = 'accuracy'      


    x1_0 , x1_1, x1_2 , x1_3 = ButterflyFFT(7,name = 'butterfly_x1')([l1_c96,l1_c224,x1_c96,x1_c224])
    
    x1_c96 = Add()([tf.math.log(x1_c96),tf.math.log(x1_2)])
    x1_c224 = Add()([tf.math.log(x1_c224),tf.math.log(x1_3)])
        
    l1_c96 = Add()([tf.math.log(l1_c96),tf.math.log(x1_0)])
    l1_c224 = Add()([tf.math.log(l1_c224),tf.math.log(x1_1)])

    
    x2_0 , x2_1, x2_2 , x2_3 =  ButterflyFFT(7,name = 'butterfly_x2')([l2_c96,l2_c224,x2_c96,x2_c224])
    
    
    x2_c96 = Add()([tf.math.log(x2_c96),tf.math.log(x2_2)])
    x2_c224 = Add()([tf.math.log(x2_c224),tf.math.log(x2_3)])
        
    l2_c96 = Add()([tf.math.log(l2_c96),tf.math.log(x2_0)])
    l2_c224 = Add()([tf.math.log(l2_c224),tf.math.log(x2_1)])   

    
    c96 = FFTLayer(name ='c{}'.format(96))([Softmax()(x1_c96),Softmax()(x2_c96)]) 
    outputs['c{}'.format(96)] = c96
    metrics['c{}'.format(96)] = 'accuracy'

    c224 = FFTLayer(name ='c{}'.format(224))([Softmax()(x1_c224),Softmax()(x2_c224)]) 
    outputs['c{}'.format(224)] = c224
    metrics['c{}'.format(224)] = 'accuracy'

    l96 = FFTLayer(name ='l-c{}'.format(96))([Softmax()(l1_c96),Softmax()(l2_c96)]) 
    outputs['l-c{}'.format(96)] = l96
    metrics['l-c{}'.format(96)] = 'accuracy'

    l224 = FFTLayer(name ='l-c{}'.format(224))([Softmax()(l1_c224),Softmax()(l2_c224)]) 
    outputs['l-c{}'.format(224)] = l224
    metrics['l-c{}'.format(224)] = 'accuracy'     
    losses = {}   
    




    for k , v in outputs.items():
        losses[k] =  tf.keras.losses.SparseCategoricalCrossentropy(from_logits= False)

    model = Model(inputs = inputs_dict,outputs = outputs)        

    return model   , losses , metrics 


def create_model(test = False,extra = False):

    
    inputs_dict = {}    
    outputs = {} 
    metrics = {}
    delta = 668
    traces_x1  = Input(shape = (delta,) ,name = 'traces_x1')
    inputs_dict['traces_x1'] = traces_x1   
 
    traces_x2  = Input(shape = (delta,) ,name = 'traces_x2')
    inputs_dict['traces_x2'] = traces_x2    
    
    Y1 = block_process(traces_x1)
    Y2 = block_process(traces_x2)

    # Represents \theta^l_{1, k} and \theta^l_{2, k} in Figure 8
    x1_c96 = dense_core(Y1, 1,  128,output_units = 3329,activated = False)
    x2_c96 = dense_core(Y2, 1,  128,output_units = 3329,activated = False)  

    Y1 = block_process(traces_x1)
    Y2 = block_process(traces_x2)

    # Represents \theta^{l-1}_{1, k} and \theta^{l-1}_{2, k} in Figure 8
    l1_c96 = dense_core(Y1, 1,  128,output_units = 3329,activated = False)
    l2_c96 = dense_core(Y2, 1,  128,output_units = 3329,activated = False)
    
 

    Y1 = block_process(traces_x1)
    Y2 = block_process(traces_x2)

    # Represents \theta^l_{1, k+p} and \theta^l_{2, k+p} in Figure 8
    x1_c224 = dense_core(Y1, 1,  128,output_units = 3329,activated = False)
    x2_c224 = dense_core(Y2, 1,  128,output_units = 3329,activated = False)


    
    Y1 = block_process(traces_x1)
    Y2 = block_process(traces_x2)

    # Represents \theta^{l-1}_{1, k+p} and \theta^{l-1}_{2, k+p} in Figure 8
    l1_c224 = dense_core(Y1, 1,  128,output_units = 3329,activated = False)
    l2_c224 = dense_core(Y2, 1,  128,output_units = 3329,activated = False)   
    
    if extra:
        # This is the model trained with an extra loss (i.e. when "extra = True")
        # It is linked to the blue lines in all Figures.
        # If extra is False, then the model represents the red line in the Figures where a red line appears.
        c96 = FFTLayer(name ='b-c{}'.format(96))([Softmax()(x1_c96),Softmax()(x2_c96)]) 
        outputs['b-c{}'.format(96)] = c96
        metrics['b-c{}'.format(96)] = 'accuracy'
    
        c224 = FFTLayer(name ='b-c{}'.format(224))([Softmax()(x1_c224),Softmax()(x2_c224)]) 
        outputs['b-c{}'.format(224)] = c224
        metrics['b-c{}'.format(224)] = 'accuracy'
    
        l96 = FFTLayer(name ='b-l-c{}'.format(96))([Softmax()(l1_c96),Softmax()(l2_c96)]) 
        outputs['b-l-c{}'.format(96)] = l96
        metrics['b-l-c{}'.format(96)] = 'accuracy'
    
        l224 = FFTLayer(name ='b-l-c{}'.format(224))([Softmax()(l1_c224),Softmax()(l2_c224)]) 
        outputs['b-l-c{}'.format(224)] = l224
        metrics['b-l-c{}'.format(224)] = 'accuracy'      

    
    if test:
        # This is the extraction of the intermediate points from the model
        # It is linked to the dashed lines in all Figures.
        outputs['x1-c96'] = x1_c96
        outputs['x1-c224'] = x1_c224
        outputs['x1-l-c96'] = l1_c96
        outputs['x1-l-c224'] = l1_c224

        outputs['x2-c96'] = x2_c96
        outputs['x2-c224'] = x2_c224
        outputs['x2-l-c96'] = l2_c96
        outputs['x2-l-c224'] = l2_c224
        
    
    x1_0 , x1_1, x1_2 , x1_3 = Butterfly(7,name = 'butterfly_x1')([l1_c96,l1_c224,x1_c96,x1_c224])
    
    

    x1_c96 = Add()([x1_c96,x1_2])
    x1_c224 = Add()([x1_c224,x1_3])
        
    l1_c96 = Add()([l1_c96,x1_0])
    l1_c224 = Add()([l1_c224,x1_1])


    
    x2_0 , x2_1, x2_2 , x2_3 =  Butterfly(7,name = 'butterfly_x2')([l2_c96,l2_c224,x2_c96,x2_c224])
    
    x2_c96 = Add()([x2_c96,x2_2])
    x2_c224 = Add()([x2_c224,x2_3])
        
    l2_c96 = Add()([l2_c96,x2_0])
    l2_c224 = Add()([l2_c224,x2_1])   

    
    c96 = FFTLayer(name ='c{}'.format(96))([Softmax()(x1_c96),Softmax()(x2_c96)]) 
    outputs['c{}'.format(96)] = c96
    metrics['c{}'.format(96)] = 'accuracy'

    c224 = FFTLayer(name ='c{}'.format(224))([Softmax()(x1_c224),Softmax()(x2_c224)]) 
    outputs['c{}'.format(224)] = c224
    metrics['c{}'.format(224)] = 'accuracy'

    l96 = FFTLayer(name ='l-c{}'.format(96))([Softmax()(l1_c96),Softmax()(l2_c96)]) 
    outputs['l-c{}'.format(96)] = l96
    metrics['l-c{}'.format(96)] = 'accuracy'

    l224 = FFTLayer(name ='l-c{}'.format(224))([Softmax()(l1_c224),Softmax()(l2_c224)]) 
    outputs['l-c{}'.format(224)] = l224
    metrics['l-c{}'.format(224)] = 'accuracy'        
    losses = {}   
    




    for k , v in outputs.items():
        losses[k] =  tf.keras.losses.SparseCategoricalCrossentropy(from_logits= False)

    model = Model(inputs = inputs_dict,outputs = outputs)        

    return model   , losses , metrics 




def create_model_single_task():

    inputs_dict = {}    
    outputs = {} 
    metrics = {}

    traces_x1  = Input(shape = (668,) ,name = 'x1')
    inputs_dict['traces_x1'] = traces_x1   
 
    traces_x2  = Input(shape = (668,) ,name = 'x2')
    inputs_dict['traces_x2'] = traces_x2  
    
    Y1 = block_process(traces_x1)
    Y2 = block_process(traces_x2)
    

    x1 = dense_core(Y1, 1,  128,output_units = 3329,activated = True)
    x2 = dense_core(Y2, 1,  128,output_units = 3329,activated = True)  
       
    x = FFTLayer(name ='x')([x1,x2]) 

    outputs['output'] = x
    metrics['output'] = 'accuracy'


    losses = {}   

    for k , v in outputs.items():
        losses[k] =  tf.keras.losses.SparseCategoricalCrossentropy(from_logits= False)

    model = Model(inputs = inputs_dict,outputs = outputs)        

    return model   , losses , metrics 


def dense_core(inputs_core,dense_blocks,dense_units,output_units = 3329,seed = 42,activated = True):
    x = inputs_core    
    for block in range(dense_blocks):
        x = Dense(dense_units, activation='selu')(x)
        x = BatchNormalization()(x)
        
    if activated:
        output_layer = Dense(output_units,activation = 'softmax')(x)   
    else:
        output_layer = Dense(output_units)(x)   

    return output_layer

#### Training high level function
def train_model(seed,n_traces,layer_idx,coeff, multi = False, fft = False, extra = False):
    batch_size = 50
    learning_rate = 0.0001
    epochs = 15
    tasks = [96,224]
        
    
    if not multi:
        Profiling , Validation  = load_dataset_single_task(n_traces,coeff,layer_idx) 
        model , loss , metrics = create_model_single_task()
        file_name = 'single_task_{}_{}_{}_{}'.format(layer_idx,coeff,seed,n_traces) 
    else:
        Profiling , Validation = load_dataset_multi_task(n_traces,tasks,8,dataset = 'training', training = True) 
        if fft:
            model , loss , metrics = create_model_FFT()        
            file_name = 'multi_task_butterfly_FFT_{}_{}'.format(seed,n_traces) 
        else:
            model , loss , metrics = create_model(extra = extra)        
            file_name = 'multi_task_butterfly_{}_{}_{}'.format(seed,n_traces, 'extra' if extra else '') 
       
    
    def scheduler(epoch):
      if epoch < 5:
          return 0.0001
      
      elif epoch % 4 == 0:
        return 0.0005
      elif epoch % 4 == 1:
        return 0.0001
      elif epoch % 4 == 2:
        return 0.0000001
      elif epoch % 4 == 3:
        return 0.0001
      else:
        return 0.0000001    
    
    Profiling = Profiling.shuffle(len(Profiling)).batch(batch_size) 
    Validation = Validation.batch(batch_size)
    


    callbacks = [tf.keras.callbacks.ModelCheckpoint(
                                        filepath= MODEL_FOLDER+ file_name+'_{epoch:04d}.h5',
                                        save_weights_only=True,
                                       )]
    callbacks.append(tf.keras.callbacks.LearningRateScheduler(scheduler)) 
    
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(loss=loss, optimizer=optimizer, metrics=metrics) 
    history = model.fit(Profiling, batch_size=batch_size, verbose = 1, epochs=epochs, validation_data=Validation,callbacks =callbacks)
    
    return 






if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Trains Neural Network Models')
    parser.add_argument('--FFT', action="store_true", dest="FFT",
                        help='Classical training of the intermediates', default=False)
    parser.add_argument('--SINGLE',   action="store_true", dest="SINGLE", help='Adding the masks to the labels', default=False)
    parser.add_argument('--MULTI',   action="store_true", dest="MULTI", help='Adding the masks to the labels', default=False)
    parser.add_argument('-l', action="store", dest="LAYER", help='Batch size',
                        type=int, default=8)  
    parser.add_argument('-t', action="store", dest="N_TRACES", help='Batch size',
                        type=int, default=100000)  
    parser.add_argument('--EXTRA',   action="store_true", dest="EXTRA", help='Adding the masks to the labels', default=False)
    args            = parser .parse_args()
  

    FFT        = args.FFT
    SINGLE        = args.SINGLE
    LAYER = args.LAYER
    N_TRACES = args.N_TRACES
    MULTI = args.MULTI
    EXTRA = args.EXTRA
 

   
    seeds = np.random.randint(0,9999,size = 1)

    exps = [0]
    prof_size = [1000,2000,5000,10000,20000,50000,100000][::-1]

    for seed in seeds:
        tf.random.set_seed(seed)
        np.random.seed(seed)
        for n_t in prof_size:
            if SINGLE:
                for layer_idx in [7,8]:
                    for coeff in [96,224]:
                        train_model(seed, n_t,layer_idx = layer_idx,coeff = coeff)
            elif MULTI:
                train_model(seed, n_t, multi = True, fft = FFT, extra = EXTRA)






                           


    print("$ Done !")
            
        
        
