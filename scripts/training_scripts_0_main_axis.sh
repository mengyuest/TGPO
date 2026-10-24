##### STL=13, 203 commands
python -m tgpo.train_tgpo -e axis_0lin_0ours_13_1007 -s 1007 -E linear -M ours -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_13_1007 -s 1007 -E linear -M ours -i 13 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_13_1007 -s 1007 -E linear -M grad -i 13 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_13_1007 -s 1007 -E linear -M cem -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_13_1007 -s 1007 -E linear -M tau-mdp -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_13_1007 -s 1007 -E linear -M rnn -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_13_1007 -s 1007 -E unicycle -M ours -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_13_1007 -s 1007 -E unicycle -M ours -i 13 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_13_1007 -s 1007 -E unicycle -M grad -i 13 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_13_1007 -s 1007 -E unicycle -M cem -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_13_1007 -s 1007 -E unicycle -M tau-mdp -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_13_1007 -s 1007 -E unicycle -M rnn -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_13_1007 -s 1007 -E panda -M ours -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_13_1007 -s 1007 -E panda -M ours -i 13 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_13_1007 -s 1007 -E panda -M grad -i 13 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_13_1007 -s 1007 -E panda -M cem -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_13_1007 -s 1007 -E panda -M tau-mdp -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_13_1007 -s 1007 -E panda -M rnn -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_13_1007 -s 1007 -E drone -M ours -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_13_1007 -s 1007 -E drone -M ours -i 13 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_13_1007 -s 1007 -E drone -M grad -i 13 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_13_1007 -s 1007 -E drone -M cem -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_13_1007 -s 1007 -E drone -M tau-mdp -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_13_1007 -s 1007 -E drone -M rnn -i 13 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_13_1007 -s 1007 -E ant -M ours -i 13 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_13_1007 -s 1007 -E ant -M ours -i 13 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_13_1007 -s 1007 -E ant -M cem -i 13 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_13_1007 -s 1007 -E ant -M tau-mdp -i 13 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_13_1007 -s 1007 -E ant -M rnn -i 13 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_13_1008 -s 1008 -E linear -M ours -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_13_1008 -s 1008 -E linear -M ours -i 13 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_13_1008 -s 1008 -E linear -M grad -i 13 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_13_1008 -s 1008 -E linear -M cem -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_13_1008 -s 1008 -E linear -M tau-mdp -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_13_1008 -s 1008 -E linear -M rnn -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_13_1008 -s 1008 -E unicycle -M ours -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_13_1008 -s 1008 -E unicycle -M ours -i 13 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_13_1008 -s 1008 -E unicycle -M grad -i 13 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_13_1008 -s 1008 -E unicycle -M cem -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_13_1008 -s 1008 -E unicycle -M tau-mdp -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_13_1008 -s 1008 -E unicycle -M rnn -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_13_1008 -s 1008 -E panda -M ours -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_13_1008 -s 1008 -E panda -M ours -i 13 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_13_1008 -s 1008 -E panda -M grad -i 13 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_13_1008 -s 1008 -E panda -M cem -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_13_1008 -s 1008 -E panda -M tau-mdp -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_13_1008 -s 1008 -E panda -M rnn -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_13_1008 -s 1008 -E drone -M ours -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_13_1008 -s 1008 -E drone -M ours -i 13 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_13_1008 -s 1008 -E drone -M grad -i 13 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_13_1008 -s 1008 -E drone -M cem -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_13_1008 -s 1008 -E drone -M tau-mdp -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_13_1008 -s 1008 -E drone -M rnn -i 13 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_13_1008 -s 1008 -E ant -M ours -i 13 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_13_1008 -s 1008 -E ant -M ours -i 13 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_13_1008 -s 1008 -E ant -M cem -i 13 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_13_1008 -s 1008 -E ant -M tau-mdp -i 13 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_13_1008 -s 1008 -E ant -M rnn -i 13 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_13_1009 -s 1009 -E linear -M ours -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_13_1009 -s 1009 -E linear -M ours -i 13 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_13_1009 -s 1009 -E linear -M grad -i 13 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_13_1009 -s 1009 -E linear -M cem -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_13_1009 -s 1009 -E linear -M tau-mdp -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_13_1009 -s 1009 -E linear -M rnn -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_13_1009 -s 1009 -E unicycle -M ours -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_13_1009 -s 1009 -E unicycle -M ours -i 13 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_13_1009 -s 1009 -E unicycle -M grad -i 13 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_13_1009 -s 1009 -E unicycle -M cem -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_13_1009 -s 1009 -E unicycle -M tau-mdp -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_13_1009 -s 1009 -E unicycle -M rnn -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_13_1009 -s 1009 -E panda -M ours -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_13_1009 -s 1009 -E panda -M ours -i 13 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_13_1009 -s 1009 -E panda -M grad -i 13 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_13_1009 -s 1009 -E panda -M cem -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_13_1009 -s 1009 -E panda -M tau-mdp -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_13_1009 -s 1009 -E panda -M rnn -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_13_1009 -s 1009 -E drone -M ours -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_13_1009 -s 1009 -E drone -M ours -i 13 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_13_1009 -s 1009 -E drone -M grad -i 13 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_13_1009 -s 1009 -E drone -M cem -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_13_1009 -s 1009 -E drone -M tau-mdp -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_13_1009 -s 1009 -E drone -M rnn -i 13 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_13_1009 -s 1009 -E ant -M ours -i 13 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_13_1009 -s 1009 -E ant -M ours -i 13 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_13_1009 -s 1009 -E ant -M cem -i 13 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_13_1009 -s 1009 -E ant -M tau-mdp -i 13 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_13_1009 -s 1009 -E ant -M rnn -i 13 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_13_1010 -s 1010 -E linear -M ours -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_13_1010 -s 1010 -E linear -M ours -i 13 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_13_1010 -s 1010 -E linear -M grad -i 13 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_13_1010 -s 1010 -E linear -M cem -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_13_1010 -s 1010 -E linear -M tau-mdp -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_13_1010 -s 1010 -E linear -M rnn -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_13_1010 -s 1010 -E unicycle -M ours -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_13_1010 -s 1010 -E unicycle -M ours -i 13 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_13_1010 -s 1010 -E unicycle -M grad -i 13 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_13_1010 -s 1010 -E unicycle -M cem -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_13_1010 -s 1010 -E unicycle -M tau-mdp -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_13_1010 -s 1010 -E unicycle -M rnn -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_13_1010 -s 1010 -E panda -M ours -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_13_1010 -s 1010 -E panda -M ours -i 13 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_13_1010 -s 1010 -E panda -M grad -i 13 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_13_1010 -s 1010 -E panda -M cem -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_13_1010 -s 1010 -E panda -M tau-mdp -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_13_1010 -s 1010 -E panda -M rnn -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_13_1010 -s 1010 -E drone -M ours -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_13_1010 -s 1010 -E drone -M ours -i 13 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_13_1010 -s 1010 -E drone -M grad -i 13 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_13_1010 -s 1010 -E drone -M cem -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_13_1010 -s 1010 -E drone -M tau-mdp -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_13_1010 -s 1010 -E drone -M rnn -i 13 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_13_1010 -s 1010 -E ant -M ours -i 13 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_13_1010 -s 1010 -E ant -M ours -i 13 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_13_1010 -s 1010 -E ant -M cem -i 13 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_13_1010 -s 1010 -E ant -M tau-mdp -i 13 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_13_1010 -s 1010 -E ant -M rnn -i 13 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_13_1011 -s 1011 -E linear -M ours -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_13_1011 -s 1011 -E linear -M ours -i 13 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_13_1011 -s 1011 -E linear -M grad -i 13 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_13_1011 -s 1011 -E linear -M cem -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_13_1011 -s 1011 -E linear -M tau-mdp -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_13_1011 -s 1011 -E linear -M rnn -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_13_1011 -s 1011 -E unicycle -M ours -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_13_1011 -s 1011 -E unicycle -M ours -i 13 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_13_1011 -s 1011 -E unicycle -M grad -i 13 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_13_1011 -s 1011 -E unicycle -M cem -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_13_1011 -s 1011 -E unicycle -M tau-mdp -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_13_1011 -s 1011 -E unicycle -M rnn -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_13_1011 -s 1011 -E panda -M ours -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_13_1011 -s 1011 -E panda -M ours -i 13 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_13_1011 -s 1011 -E panda -M grad -i 13 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_13_1011 -s 1011 -E panda -M cem -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_13_1011 -s 1011 -E panda -M tau-mdp -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_13_1011 -s 1011 -E panda -M rnn -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_13_1011 -s 1011 -E drone -M ours -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_13_1011 -s 1011 -E drone -M ours -i 13 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_13_1011 -s 1011 -E drone -M grad -i 13 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_13_1011 -s 1011 -E drone -M cem -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_13_1011 -s 1011 -E drone -M tau-mdp -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_13_1011 -s 1011 -E drone -M rnn -i 13 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_13_1011 -s 1011 -E ant -M ours -i 13 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_13_1011 -s 1011 -E ant -M ours -i 13 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_13_1011 -s 1011 -E ant -M cem -i 13 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_13_1011 -s 1011 -E ant -M tau-mdp -i 13 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_13_1011 -s 1011 -E ant -M rnn -i 13 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_13_1012 -s 1012 -E linear -M ours -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_13_1012 -s 1012 -E linear -M ours -i 13 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_13_1012 -s 1012 -E linear -M grad -i 13 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_13_1012 -s 1012 -E linear -M cem -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_13_1012 -s 1012 -E linear -M tau-mdp -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_13_1012 -s 1012 -E linear -M rnn -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_13_1012 -s 1012 -E unicycle -M ours -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_13_1012 -s 1012 -E unicycle -M ours -i 13 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_13_1012 -s 1012 -E unicycle -M grad -i 13 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_13_1012 -s 1012 -E unicycle -M cem -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_13_1012 -s 1012 -E unicycle -M tau-mdp -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_13_1012 -s 1012 -E unicycle -M rnn -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_13_1012 -s 1012 -E panda -M ours -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_13_1012 -s 1012 -E panda -M ours -i 13 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_13_1012 -s 1012 -E panda -M grad -i 13 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_13_1012 -s 1012 -E panda -M cem -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_13_1012 -s 1012 -E panda -M tau-mdp -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_13_1012 -s 1012 -E panda -M rnn -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_13_1012 -s 1012 -E drone -M ours -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_13_1012 -s 1012 -E drone -M ours -i 13 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_13_1012 -s 1012 -E drone -M grad -i 13 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_13_1012 -s 1012 -E drone -M cem -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_13_1012 -s 1012 -E drone -M tau-mdp -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_13_1012 -s 1012 -E drone -M rnn -i 13 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_13_1012 -s 1012 -E ant -M ours -i 13 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_13_1012 -s 1012 -E ant -M ours -i 13 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_13_1012 -s 1012 -E ant -M cem -i 13 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_13_1012 -s 1012 -E ant -M tau-mdp -i 13 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_13_1012 -s 1012 -E ant -M rnn -i 13 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_13_1013 -s 1013 -E linear -M ours -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_13_1013 -s 1013 -E linear -M ours -i 13 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_13_1013 -s 1013 -E linear -M grad -i 13 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_13_1013 -s 1013 -E linear -M cem -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_13_1013 -s 1013 -E linear -M tau-mdp -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_13_1013 -s 1013 -E linear -M rnn -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_13_1013 -s 1013 -E unicycle -M ours -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_13_1013 -s 1013 -E unicycle -M ours -i 13 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_13_1013 -s 1013 -E unicycle -M grad -i 13 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_13_1013 -s 1013 -E unicycle -M cem -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_13_1013 -s 1013 -E unicycle -M tau-mdp -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_13_1013 -s 1013 -E unicycle -M rnn -i 13 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_13_1013 -s 1013 -E panda -M ours -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_13_1013 -s 1013 -E panda -M ours -i 13 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_13_1013 -s 1013 -E panda -M grad -i 13 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_13_1013 -s 1013 -E panda -M cem -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_13_1013 -s 1013 -E panda -M tau-mdp -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_13_1013 -s 1013 -E panda -M rnn -i 13 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_13_1013 -s 1013 -E drone -M ours -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_13_1013 -s 1013 -E drone -M ours -i 13 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_13_1013 -s 1013 -E drone -M grad -i 13 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_13_1013 -s 1013 -E drone -M cem -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_13_1013 -s 1013 -E drone -M tau-mdp -i 13 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_13_1013 -s 1013 -E drone -M rnn -i 13 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_13_1013 -s 1013 -E ant -M ours -i 13 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_13_1013 -s 1013 -E ant -M ours -i 13 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_13_1013 -s 1013 -E ant -M cem -i 13 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_13_1013 -s 1013 -E ant -M tau-mdp -i 13 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_13_1013 -s 1013 -E ant -M rnn -i 13 -T 2000 --nt 200 --n_chunks 50


##### STL=14, 203 commands
python -m tgpo.train_tgpo -e axis_0lin_0ours_14_1007 -s 1007 -E linear -M ours -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_14_1007 -s 1007 -E linear -M ours -i 14 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_14_1007 -s 1007 -E linear -M grad -i 14 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_14_1007 -s 1007 -E linear -M cem -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_14_1007 -s 1007 -E linear -M tau-mdp -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_14_1007 -s 1007 -E linear -M rnn -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_14_1007 -s 1007 -E unicycle -M ours -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_14_1007 -s 1007 -E unicycle -M ours -i 14 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_14_1007 -s 1007 -E unicycle -M grad -i 14 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_14_1007 -s 1007 -E unicycle -M cem -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_14_1007 -s 1007 -E unicycle -M tau-mdp -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_14_1007 -s 1007 -E unicycle -M rnn -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_14_1007 -s 1007 -E panda -M ours -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_14_1007 -s 1007 -E panda -M ours -i 14 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_14_1007 -s 1007 -E panda -M grad -i 14 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_14_1007 -s 1007 -E panda -M cem -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_14_1007 -s 1007 -E panda -M tau-mdp -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_14_1007 -s 1007 -E panda -M rnn -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_14_1007 -s 1007 -E drone -M ours -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_14_1007 -s 1007 -E drone -M ours -i 14 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_14_1007 -s 1007 -E drone -M grad -i 14 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_14_1007 -s 1007 -E drone -M cem -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_14_1007 -s 1007 -E drone -M tau-mdp -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_14_1007 -s 1007 -E drone -M rnn -i 14 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_14_1007 -s 1007 -E ant -M ours -i 14 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_14_1007 -s 1007 -E ant -M ours -i 14 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_14_1007 -s 1007 -E ant -M cem -i 14 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_14_1007 -s 1007 -E ant -M tau-mdp -i 14 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_14_1007 -s 1007 -E ant -M rnn -i 14 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_14_1008 -s 1008 -E linear -M ours -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_14_1008 -s 1008 -E linear -M ours -i 14 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_14_1008 -s 1008 -E linear -M grad -i 14 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_14_1008 -s 1008 -E linear -M cem -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_14_1008 -s 1008 -E linear -M tau-mdp -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_14_1008 -s 1008 -E linear -M rnn -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_14_1008 -s 1008 -E unicycle -M ours -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_14_1008 -s 1008 -E unicycle -M ours -i 14 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_14_1008 -s 1008 -E unicycle -M grad -i 14 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_14_1008 -s 1008 -E unicycle -M cem -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_14_1008 -s 1008 -E unicycle -M tau-mdp -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_14_1008 -s 1008 -E unicycle -M rnn -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_14_1008 -s 1008 -E panda -M ours -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_14_1008 -s 1008 -E panda -M ours -i 14 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_14_1008 -s 1008 -E panda -M grad -i 14 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_14_1008 -s 1008 -E panda -M cem -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_14_1008 -s 1008 -E panda -M tau-mdp -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_14_1008 -s 1008 -E panda -M rnn -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_14_1008 -s 1008 -E drone -M ours -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_14_1008 -s 1008 -E drone -M ours -i 14 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_14_1008 -s 1008 -E drone -M grad -i 14 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_14_1008 -s 1008 -E drone -M cem -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_14_1008 -s 1008 -E drone -M tau-mdp -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_14_1008 -s 1008 -E drone -M rnn -i 14 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_14_1008 -s 1008 -E ant -M ours -i 14 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_14_1008 -s 1008 -E ant -M ours -i 14 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_14_1008 -s 1008 -E ant -M cem -i 14 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_14_1008 -s 1008 -E ant -M tau-mdp -i 14 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_14_1008 -s 1008 -E ant -M rnn -i 14 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_14_1009 -s 1009 -E linear -M ours -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_14_1009 -s 1009 -E linear -M ours -i 14 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_14_1009 -s 1009 -E linear -M grad -i 14 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_14_1009 -s 1009 -E linear -M cem -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_14_1009 -s 1009 -E linear -M tau-mdp -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_14_1009 -s 1009 -E linear -M rnn -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_14_1009 -s 1009 -E unicycle -M ours -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_14_1009 -s 1009 -E unicycle -M ours -i 14 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_14_1009 -s 1009 -E unicycle -M grad -i 14 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_14_1009 -s 1009 -E unicycle -M cem -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_14_1009 -s 1009 -E unicycle -M tau-mdp -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_14_1009 -s 1009 -E unicycle -M rnn -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_14_1009 -s 1009 -E panda -M ours -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_14_1009 -s 1009 -E panda -M ours -i 14 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_14_1009 -s 1009 -E panda -M grad -i 14 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_14_1009 -s 1009 -E panda -M cem -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_14_1009 -s 1009 -E panda -M tau-mdp -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_14_1009 -s 1009 -E panda -M rnn -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_14_1009 -s 1009 -E drone -M ours -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_14_1009 -s 1009 -E drone -M ours -i 14 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_14_1009 -s 1009 -E drone -M grad -i 14 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_14_1009 -s 1009 -E drone -M cem -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_14_1009 -s 1009 -E drone -M tau-mdp -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_14_1009 -s 1009 -E drone -M rnn -i 14 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_14_1009 -s 1009 -E ant -M ours -i 14 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_14_1009 -s 1009 -E ant -M ours -i 14 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_14_1009 -s 1009 -E ant -M cem -i 14 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_14_1009 -s 1009 -E ant -M tau-mdp -i 14 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_14_1009 -s 1009 -E ant -M rnn -i 14 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_14_1010 -s 1010 -E linear -M ours -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_14_1010 -s 1010 -E linear -M ours -i 14 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_14_1010 -s 1010 -E linear -M grad -i 14 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_14_1010 -s 1010 -E linear -M cem -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_14_1010 -s 1010 -E linear -M tau-mdp -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_14_1010 -s 1010 -E linear -M rnn -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_14_1010 -s 1010 -E unicycle -M ours -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_14_1010 -s 1010 -E unicycle -M ours -i 14 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_14_1010 -s 1010 -E unicycle -M grad -i 14 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_14_1010 -s 1010 -E unicycle -M cem -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_14_1010 -s 1010 -E unicycle -M tau-mdp -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_14_1010 -s 1010 -E unicycle -M rnn -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_14_1010 -s 1010 -E panda -M ours -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_14_1010 -s 1010 -E panda -M ours -i 14 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_14_1010 -s 1010 -E panda -M grad -i 14 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_14_1010 -s 1010 -E panda -M cem -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_14_1010 -s 1010 -E panda -M tau-mdp -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_14_1010 -s 1010 -E panda -M rnn -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_14_1010 -s 1010 -E drone -M ours -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_14_1010 -s 1010 -E drone -M ours -i 14 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_14_1010 -s 1010 -E drone -M grad -i 14 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_14_1010 -s 1010 -E drone -M cem -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_14_1010 -s 1010 -E drone -M tau-mdp -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_14_1010 -s 1010 -E drone -M rnn -i 14 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_14_1010 -s 1010 -E ant -M ours -i 14 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_14_1010 -s 1010 -E ant -M ours -i 14 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_14_1010 -s 1010 -E ant -M cem -i 14 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_14_1010 -s 1010 -E ant -M tau-mdp -i 14 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_14_1010 -s 1010 -E ant -M rnn -i 14 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_14_1011 -s 1011 -E linear -M ours -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_14_1011 -s 1011 -E linear -M ours -i 14 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_14_1011 -s 1011 -E linear -M grad -i 14 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_14_1011 -s 1011 -E linear -M cem -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_14_1011 -s 1011 -E linear -M tau-mdp -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_14_1011 -s 1011 -E linear -M rnn -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_14_1011 -s 1011 -E unicycle -M ours -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_14_1011 -s 1011 -E unicycle -M ours -i 14 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_14_1011 -s 1011 -E unicycle -M grad -i 14 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_14_1011 -s 1011 -E unicycle -M cem -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_14_1011 -s 1011 -E unicycle -M tau-mdp -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_14_1011 -s 1011 -E unicycle -M rnn -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_14_1011 -s 1011 -E panda -M ours -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_14_1011 -s 1011 -E panda -M ours -i 14 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_14_1011 -s 1011 -E panda -M grad -i 14 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_14_1011 -s 1011 -E panda -M cem -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_14_1011 -s 1011 -E panda -M tau-mdp -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_14_1011 -s 1011 -E panda -M rnn -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_14_1011 -s 1011 -E drone -M ours -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_14_1011 -s 1011 -E drone -M ours -i 14 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_14_1011 -s 1011 -E drone -M grad -i 14 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_14_1011 -s 1011 -E drone -M cem -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_14_1011 -s 1011 -E drone -M tau-mdp -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_14_1011 -s 1011 -E drone -M rnn -i 14 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_14_1011 -s 1011 -E ant -M ours -i 14 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_14_1011 -s 1011 -E ant -M ours -i 14 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_14_1011 -s 1011 -E ant -M cem -i 14 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_14_1011 -s 1011 -E ant -M tau-mdp -i 14 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_14_1011 -s 1011 -E ant -M rnn -i 14 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_14_1012 -s 1012 -E linear -M ours -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_14_1012 -s 1012 -E linear -M ours -i 14 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_14_1012 -s 1012 -E linear -M grad -i 14 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_14_1012 -s 1012 -E linear -M cem -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_14_1012 -s 1012 -E linear -M tau-mdp -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_14_1012 -s 1012 -E linear -M rnn -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_14_1012 -s 1012 -E unicycle -M ours -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_14_1012 -s 1012 -E unicycle -M ours -i 14 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_14_1012 -s 1012 -E unicycle -M grad -i 14 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_14_1012 -s 1012 -E unicycle -M cem -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_14_1012 -s 1012 -E unicycle -M tau-mdp -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_14_1012 -s 1012 -E unicycle -M rnn -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_14_1012 -s 1012 -E panda -M ours -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_14_1012 -s 1012 -E panda -M ours -i 14 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_14_1012 -s 1012 -E panda -M grad -i 14 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_14_1012 -s 1012 -E panda -M cem -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_14_1012 -s 1012 -E panda -M tau-mdp -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_14_1012 -s 1012 -E panda -M rnn -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_14_1012 -s 1012 -E drone -M ours -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_14_1012 -s 1012 -E drone -M ours -i 14 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_14_1012 -s 1012 -E drone -M grad -i 14 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_14_1012 -s 1012 -E drone -M cem -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_14_1012 -s 1012 -E drone -M tau-mdp -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_14_1012 -s 1012 -E drone -M rnn -i 14 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_14_1012 -s 1012 -E ant -M ours -i 14 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_14_1012 -s 1012 -E ant -M ours -i 14 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_14_1012 -s 1012 -E ant -M cem -i 14 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_14_1012 -s 1012 -E ant -M tau-mdp -i 14 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_14_1012 -s 1012 -E ant -M rnn -i 14 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_14_1013 -s 1013 -E linear -M ours -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_14_1013 -s 1013 -E linear -M ours -i 14 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_14_1013 -s 1013 -E linear -M grad -i 14 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_14_1013 -s 1013 -E linear -M cem -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_14_1013 -s 1013 -E linear -M tau-mdp -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_14_1013 -s 1013 -E linear -M rnn -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_14_1013 -s 1013 -E unicycle -M ours -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_14_1013 -s 1013 -E unicycle -M ours -i 14 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_14_1013 -s 1013 -E unicycle -M grad -i 14 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_14_1013 -s 1013 -E unicycle -M cem -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_14_1013 -s 1013 -E unicycle -M tau-mdp -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_14_1013 -s 1013 -E unicycle -M rnn -i 14 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_14_1013 -s 1013 -E panda -M ours -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_14_1013 -s 1013 -E panda -M ours -i 14 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_14_1013 -s 1013 -E panda -M grad -i 14 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_14_1013 -s 1013 -E panda -M cem -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_14_1013 -s 1013 -E panda -M tau-mdp -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_14_1013 -s 1013 -E panda -M rnn -i 14 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_14_1013 -s 1013 -E drone -M ours -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_14_1013 -s 1013 -E drone -M ours -i 14 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_14_1013 -s 1013 -E drone -M grad -i 14 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_14_1013 -s 1013 -E drone -M cem -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_14_1013 -s 1013 -E drone -M tau-mdp -i 14 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_14_1013 -s 1013 -E drone -M rnn -i 14 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_14_1013 -s 1013 -E ant -M ours -i 14 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_14_1013 -s 1013 -E ant -M ours -i 14 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_14_1013 -s 1013 -E ant -M cem -i 14 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_14_1013 -s 1013 -E ant -M tau-mdp -i 14 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_14_1013 -s 1013 -E ant -M rnn -i 14 -T 2000 --nt 200 --n_chunks 50


##### STL=15, 203 commands
python -m tgpo.train_tgpo -e axis_0lin_0ours_15_1007 -s 1007 -E linear -M ours -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_15_1007 -s 1007 -E linear -M ours -i 15 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_15_1007 -s 1007 -E linear -M grad -i 15 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_15_1007 -s 1007 -E linear -M cem -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_15_1007 -s 1007 -E linear -M tau-mdp -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_15_1007 -s 1007 -E linear -M rnn -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_15_1007 -s 1007 -E unicycle -M ours -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_15_1007 -s 1007 -E unicycle -M ours -i 15 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_15_1007 -s 1007 -E unicycle -M grad -i 15 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_15_1007 -s 1007 -E unicycle -M cem -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_15_1007 -s 1007 -E unicycle -M tau-mdp -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_15_1007 -s 1007 -E unicycle -M rnn -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_15_1007 -s 1007 -E panda -M ours -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_15_1007 -s 1007 -E panda -M ours -i 15 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_15_1007 -s 1007 -E panda -M grad -i 15 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_15_1007 -s 1007 -E panda -M cem -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_15_1007 -s 1007 -E panda -M tau-mdp -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_15_1007 -s 1007 -E panda -M rnn -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_15_1007 -s 1007 -E drone -M ours -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_15_1007 -s 1007 -E drone -M ours -i 15 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_15_1007 -s 1007 -E drone -M grad -i 15 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_15_1007 -s 1007 -E drone -M cem -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_15_1007 -s 1007 -E drone -M tau-mdp -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_15_1007 -s 1007 -E drone -M rnn -i 15 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_15_1007 -s 1007 -E ant -M ours -i 15 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_15_1007 -s 1007 -E ant -M ours -i 15 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_15_1007 -s 1007 -E ant -M cem -i 15 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_15_1007 -s 1007 -E ant -M tau-mdp -i 15 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_15_1007 -s 1007 -E ant -M rnn -i 15 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_15_1008 -s 1008 -E linear -M ours -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_15_1008 -s 1008 -E linear -M ours -i 15 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_15_1008 -s 1008 -E linear -M grad -i 15 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_15_1008 -s 1008 -E linear -M cem -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_15_1008 -s 1008 -E linear -M tau-mdp -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_15_1008 -s 1008 -E linear -M rnn -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_15_1008 -s 1008 -E unicycle -M ours -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_15_1008 -s 1008 -E unicycle -M ours -i 15 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_15_1008 -s 1008 -E unicycle -M grad -i 15 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_15_1008 -s 1008 -E unicycle -M cem -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_15_1008 -s 1008 -E unicycle -M tau-mdp -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_15_1008 -s 1008 -E unicycle -M rnn -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_15_1008 -s 1008 -E panda -M ours -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_15_1008 -s 1008 -E panda -M ours -i 15 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_15_1008 -s 1008 -E panda -M grad -i 15 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_15_1008 -s 1008 -E panda -M cem -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_15_1008 -s 1008 -E panda -M tau-mdp -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_15_1008 -s 1008 -E panda -M rnn -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_15_1008 -s 1008 -E drone -M ours -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_15_1008 -s 1008 -E drone -M ours -i 15 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_15_1008 -s 1008 -E drone -M grad -i 15 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_15_1008 -s 1008 -E drone -M cem -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_15_1008 -s 1008 -E drone -M tau-mdp -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_15_1008 -s 1008 -E drone -M rnn -i 15 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_15_1008 -s 1008 -E ant -M ours -i 15 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_15_1008 -s 1008 -E ant -M ours -i 15 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_15_1008 -s 1008 -E ant -M cem -i 15 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_15_1008 -s 1008 -E ant -M tau-mdp -i 15 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_15_1008 -s 1008 -E ant -M rnn -i 15 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_15_1009 -s 1009 -E linear -M ours -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_15_1009 -s 1009 -E linear -M ours -i 15 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_15_1009 -s 1009 -E linear -M grad -i 15 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_15_1009 -s 1009 -E linear -M cem -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_15_1009 -s 1009 -E linear -M tau-mdp -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_15_1009 -s 1009 -E linear -M rnn -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_15_1009 -s 1009 -E unicycle -M ours -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_15_1009 -s 1009 -E unicycle -M ours -i 15 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_15_1009 -s 1009 -E unicycle -M grad -i 15 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_15_1009 -s 1009 -E unicycle -M cem -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_15_1009 -s 1009 -E unicycle -M tau-mdp -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_15_1009 -s 1009 -E unicycle -M rnn -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_15_1009 -s 1009 -E panda -M ours -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_15_1009 -s 1009 -E panda -M ours -i 15 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_15_1009 -s 1009 -E panda -M grad -i 15 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_15_1009 -s 1009 -E panda -M cem -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_15_1009 -s 1009 -E panda -M tau-mdp -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_15_1009 -s 1009 -E panda -M rnn -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_15_1009 -s 1009 -E drone -M ours -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_15_1009 -s 1009 -E drone -M ours -i 15 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_15_1009 -s 1009 -E drone -M grad -i 15 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_15_1009 -s 1009 -E drone -M cem -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_15_1009 -s 1009 -E drone -M tau-mdp -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_15_1009 -s 1009 -E drone -M rnn -i 15 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_15_1009 -s 1009 -E ant -M ours -i 15 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_15_1009 -s 1009 -E ant -M ours -i 15 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_15_1009 -s 1009 -E ant -M cem -i 15 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_15_1009 -s 1009 -E ant -M tau-mdp -i 15 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_15_1009 -s 1009 -E ant -M rnn -i 15 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_15_1010 -s 1010 -E linear -M ours -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_15_1010 -s 1010 -E linear -M ours -i 15 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_15_1010 -s 1010 -E linear -M grad -i 15 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_15_1010 -s 1010 -E linear -M cem -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_15_1010 -s 1010 -E linear -M tau-mdp -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_15_1010 -s 1010 -E linear -M rnn -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_15_1010 -s 1010 -E unicycle -M ours -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_15_1010 -s 1010 -E unicycle -M ours -i 15 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_15_1010 -s 1010 -E unicycle -M grad -i 15 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_15_1010 -s 1010 -E unicycle -M cem -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_15_1010 -s 1010 -E unicycle -M tau-mdp -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_15_1010 -s 1010 -E unicycle -M rnn -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_15_1010 -s 1010 -E panda -M ours -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_15_1010 -s 1010 -E panda -M ours -i 15 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_15_1010 -s 1010 -E panda -M grad -i 15 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_15_1010 -s 1010 -E panda -M cem -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_15_1010 -s 1010 -E panda -M tau-mdp -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_15_1010 -s 1010 -E panda -M rnn -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_15_1010 -s 1010 -E drone -M ours -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_15_1010 -s 1010 -E drone -M ours -i 15 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_15_1010 -s 1010 -E drone -M grad -i 15 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_15_1010 -s 1010 -E drone -M cem -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_15_1010 -s 1010 -E drone -M tau-mdp -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_15_1010 -s 1010 -E drone -M rnn -i 15 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_15_1010 -s 1010 -E ant -M ours -i 15 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_15_1010 -s 1010 -E ant -M ours -i 15 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_15_1010 -s 1010 -E ant -M cem -i 15 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_15_1010 -s 1010 -E ant -M tau-mdp -i 15 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_15_1010 -s 1010 -E ant -M rnn -i 15 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_15_1011 -s 1011 -E linear -M ours -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_15_1011 -s 1011 -E linear -M ours -i 15 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_15_1011 -s 1011 -E linear -M grad -i 15 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_15_1011 -s 1011 -E linear -M cem -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_15_1011 -s 1011 -E linear -M tau-mdp -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_15_1011 -s 1011 -E linear -M rnn -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_15_1011 -s 1011 -E unicycle -M ours -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_15_1011 -s 1011 -E unicycle -M ours -i 15 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_15_1011 -s 1011 -E unicycle -M grad -i 15 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_15_1011 -s 1011 -E unicycle -M cem -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_15_1011 -s 1011 -E unicycle -M tau-mdp -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_15_1011 -s 1011 -E unicycle -M rnn -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_15_1011 -s 1011 -E panda -M ours -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_15_1011 -s 1011 -E panda -M ours -i 15 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_15_1011 -s 1011 -E panda -M grad -i 15 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_15_1011 -s 1011 -E panda -M cem -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_15_1011 -s 1011 -E panda -M tau-mdp -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_15_1011 -s 1011 -E panda -M rnn -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_15_1011 -s 1011 -E drone -M ours -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_15_1011 -s 1011 -E drone -M ours -i 15 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_15_1011 -s 1011 -E drone -M grad -i 15 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_15_1011 -s 1011 -E drone -M cem -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_15_1011 -s 1011 -E drone -M tau-mdp -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_15_1011 -s 1011 -E drone -M rnn -i 15 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_15_1011 -s 1011 -E ant -M ours -i 15 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_15_1011 -s 1011 -E ant -M ours -i 15 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_15_1011 -s 1011 -E ant -M cem -i 15 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_15_1011 -s 1011 -E ant -M tau-mdp -i 15 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_15_1011 -s 1011 -E ant -M rnn -i 15 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_15_1012 -s 1012 -E linear -M ours -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_15_1012 -s 1012 -E linear -M ours -i 15 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_15_1012 -s 1012 -E linear -M grad -i 15 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_15_1012 -s 1012 -E linear -M cem -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_15_1012 -s 1012 -E linear -M tau-mdp -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_15_1012 -s 1012 -E linear -M rnn -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_15_1012 -s 1012 -E unicycle -M ours -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_15_1012 -s 1012 -E unicycle -M ours -i 15 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_15_1012 -s 1012 -E unicycle -M grad -i 15 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_15_1012 -s 1012 -E unicycle -M cem -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_15_1012 -s 1012 -E unicycle -M tau-mdp -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_15_1012 -s 1012 -E unicycle -M rnn -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_15_1012 -s 1012 -E panda -M ours -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_15_1012 -s 1012 -E panda -M ours -i 15 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_15_1012 -s 1012 -E panda -M grad -i 15 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_15_1012 -s 1012 -E panda -M cem -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_15_1012 -s 1012 -E panda -M tau-mdp -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_15_1012 -s 1012 -E panda -M rnn -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_15_1012 -s 1012 -E drone -M ours -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_15_1012 -s 1012 -E drone -M ours -i 15 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_15_1012 -s 1012 -E drone -M grad -i 15 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_15_1012 -s 1012 -E drone -M cem -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_15_1012 -s 1012 -E drone -M tau-mdp -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_15_1012 -s 1012 -E drone -M rnn -i 15 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_15_1012 -s 1012 -E ant -M ours -i 15 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_15_1012 -s 1012 -E ant -M ours -i 15 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_15_1012 -s 1012 -E ant -M cem -i 15 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_15_1012 -s 1012 -E ant -M tau-mdp -i 15 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_15_1012 -s 1012 -E ant -M rnn -i 15 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_15_1013 -s 1013 -E linear -M ours -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_15_1013 -s 1013 -E linear -M ours -i 15 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_15_1013 -s 1013 -E linear -M grad -i 15 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_15_1013 -s 1013 -E linear -M cem -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_15_1013 -s 1013 -E linear -M tau-mdp -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_15_1013 -s 1013 -E linear -M rnn -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_15_1013 -s 1013 -E unicycle -M ours -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_15_1013 -s 1013 -E unicycle -M ours -i 15 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_15_1013 -s 1013 -E unicycle -M grad -i 15 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_15_1013 -s 1013 -E unicycle -M cem -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_15_1013 -s 1013 -E unicycle -M tau-mdp -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_15_1013 -s 1013 -E unicycle -M rnn -i 15 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_15_1013 -s 1013 -E panda -M ours -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_15_1013 -s 1013 -E panda -M ours -i 15 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_15_1013 -s 1013 -E panda -M grad -i 15 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_15_1013 -s 1013 -E panda -M cem -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_15_1013 -s 1013 -E panda -M tau-mdp -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_15_1013 -s 1013 -E panda -M rnn -i 15 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_15_1013 -s 1013 -E drone -M ours -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_15_1013 -s 1013 -E drone -M ours -i 15 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_15_1013 -s 1013 -E drone -M grad -i 15 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_15_1013 -s 1013 -E drone -M cem -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_15_1013 -s 1013 -E drone -M tau-mdp -i 15 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_15_1013 -s 1013 -E drone -M rnn -i 15 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_15_1013 -s 1013 -E ant -M ours -i 15 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_15_1013 -s 1013 -E ant -M ours -i 15 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_15_1013 -s 1013 -E ant -M cem -i 15 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_15_1013 -s 1013 -E ant -M tau-mdp -i 15 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_15_1013 -s 1013 -E ant -M rnn -i 15 -T 2000 --nt 200 --n_chunks 50


##### STL=16, 203 commands
python -m tgpo.train_tgpo -e axis_0lin_0ours_16_1007 -s 1007 -E linear -M ours -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_16_1007 -s 1007 -E linear -M ours -i 16 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_16_1007 -s 1007 -E linear -M grad -i 16 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_16_1007 -s 1007 -E linear -M cem -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_16_1007 -s 1007 -E linear -M tau-mdp -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_16_1007 -s 1007 -E linear -M rnn -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_16_1007 -s 1007 -E unicycle -M ours -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_16_1007 -s 1007 -E unicycle -M ours -i 16 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_16_1007 -s 1007 -E unicycle -M grad -i 16 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_16_1007 -s 1007 -E unicycle -M cem -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_16_1007 -s 1007 -E unicycle -M tau-mdp -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_16_1007 -s 1007 -E unicycle -M rnn -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_16_1007 -s 1007 -E panda -M ours -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_16_1007 -s 1007 -E panda -M ours -i 16 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_16_1007 -s 1007 -E panda -M grad -i 16 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_16_1007 -s 1007 -E panda -M cem -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_16_1007 -s 1007 -E panda -M tau-mdp -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_16_1007 -s 1007 -E panda -M rnn -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_16_1007 -s 1007 -E drone -M ours -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_16_1007 -s 1007 -E drone -M ours -i 16 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_16_1007 -s 1007 -E drone -M grad -i 16 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_16_1007 -s 1007 -E drone -M cem -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_16_1007 -s 1007 -E drone -M tau-mdp -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_16_1007 -s 1007 -E drone -M rnn -i 16 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_16_1007 -s 1007 -E ant -M ours -i 16 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_16_1007 -s 1007 -E ant -M ours -i 16 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_16_1007 -s 1007 -E ant -M cem -i 16 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_16_1007 -s 1007 -E ant -M tau-mdp -i 16 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_16_1007 -s 1007 -E ant -M rnn -i 16 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_16_1008 -s 1008 -E linear -M ours -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_16_1008 -s 1008 -E linear -M ours -i 16 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_16_1008 -s 1008 -E linear -M grad -i 16 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_16_1008 -s 1008 -E linear -M cem -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_16_1008 -s 1008 -E linear -M tau-mdp -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_16_1008 -s 1008 -E linear -M rnn -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_16_1008 -s 1008 -E unicycle -M ours -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_16_1008 -s 1008 -E unicycle -M ours -i 16 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_16_1008 -s 1008 -E unicycle -M grad -i 16 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_16_1008 -s 1008 -E unicycle -M cem -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_16_1008 -s 1008 -E unicycle -M tau-mdp -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_16_1008 -s 1008 -E unicycle -M rnn -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_16_1008 -s 1008 -E panda -M ours -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_16_1008 -s 1008 -E panda -M ours -i 16 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_16_1008 -s 1008 -E panda -M grad -i 16 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_16_1008 -s 1008 -E panda -M cem -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_16_1008 -s 1008 -E panda -M tau-mdp -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_16_1008 -s 1008 -E panda -M rnn -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_16_1008 -s 1008 -E drone -M ours -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_16_1008 -s 1008 -E drone -M ours -i 16 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_16_1008 -s 1008 -E drone -M grad -i 16 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_16_1008 -s 1008 -E drone -M cem -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_16_1008 -s 1008 -E drone -M tau-mdp -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_16_1008 -s 1008 -E drone -M rnn -i 16 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_16_1008 -s 1008 -E ant -M ours -i 16 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_16_1008 -s 1008 -E ant -M ours -i 16 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_16_1008 -s 1008 -E ant -M cem -i 16 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_16_1008 -s 1008 -E ant -M tau-mdp -i 16 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_16_1008 -s 1008 -E ant -M rnn -i 16 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_16_1009 -s 1009 -E linear -M ours -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_16_1009 -s 1009 -E linear -M ours -i 16 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_16_1009 -s 1009 -E linear -M grad -i 16 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_16_1009 -s 1009 -E linear -M cem -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_16_1009 -s 1009 -E linear -M tau-mdp -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_16_1009 -s 1009 -E linear -M rnn -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_16_1009 -s 1009 -E unicycle -M ours -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_16_1009 -s 1009 -E unicycle -M ours -i 16 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_16_1009 -s 1009 -E unicycle -M grad -i 16 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_16_1009 -s 1009 -E unicycle -M cem -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_16_1009 -s 1009 -E unicycle -M tau-mdp -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_16_1009 -s 1009 -E unicycle -M rnn -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_16_1009 -s 1009 -E panda -M ours -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_16_1009 -s 1009 -E panda -M ours -i 16 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_16_1009 -s 1009 -E panda -M grad -i 16 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_16_1009 -s 1009 -E panda -M cem -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_16_1009 -s 1009 -E panda -M tau-mdp -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_16_1009 -s 1009 -E panda -M rnn -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_16_1009 -s 1009 -E drone -M ours -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_16_1009 -s 1009 -E drone -M ours -i 16 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_16_1009 -s 1009 -E drone -M grad -i 16 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_16_1009 -s 1009 -E drone -M cem -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_16_1009 -s 1009 -E drone -M tau-mdp -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_16_1009 -s 1009 -E drone -M rnn -i 16 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_16_1009 -s 1009 -E ant -M ours -i 16 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_16_1009 -s 1009 -E ant -M ours -i 16 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_16_1009 -s 1009 -E ant -M cem -i 16 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_16_1009 -s 1009 -E ant -M tau-mdp -i 16 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_16_1009 -s 1009 -E ant -M rnn -i 16 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_16_1010 -s 1010 -E linear -M ours -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_16_1010 -s 1010 -E linear -M ours -i 16 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_16_1010 -s 1010 -E linear -M grad -i 16 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_16_1010 -s 1010 -E linear -M cem -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_16_1010 -s 1010 -E linear -M tau-mdp -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_16_1010 -s 1010 -E linear -M rnn -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_16_1010 -s 1010 -E unicycle -M ours -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_16_1010 -s 1010 -E unicycle -M ours -i 16 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_16_1010 -s 1010 -E unicycle -M grad -i 16 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_16_1010 -s 1010 -E unicycle -M cem -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_16_1010 -s 1010 -E unicycle -M tau-mdp -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_16_1010 -s 1010 -E unicycle -M rnn -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_16_1010 -s 1010 -E panda -M ours -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_16_1010 -s 1010 -E panda -M ours -i 16 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_16_1010 -s 1010 -E panda -M grad -i 16 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_16_1010 -s 1010 -E panda -M cem -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_16_1010 -s 1010 -E panda -M tau-mdp -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_16_1010 -s 1010 -E panda -M rnn -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_16_1010 -s 1010 -E drone -M ours -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_16_1010 -s 1010 -E drone -M ours -i 16 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_16_1010 -s 1010 -E drone -M grad -i 16 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_16_1010 -s 1010 -E drone -M cem -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_16_1010 -s 1010 -E drone -M tau-mdp -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_16_1010 -s 1010 -E drone -M rnn -i 16 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_16_1010 -s 1010 -E ant -M ours -i 16 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_16_1010 -s 1010 -E ant -M ours -i 16 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_16_1010 -s 1010 -E ant -M cem -i 16 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_16_1010 -s 1010 -E ant -M tau-mdp -i 16 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_16_1010 -s 1010 -E ant -M rnn -i 16 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_16_1011 -s 1011 -E linear -M ours -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_16_1011 -s 1011 -E linear -M ours -i 16 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_16_1011 -s 1011 -E linear -M grad -i 16 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_16_1011 -s 1011 -E linear -M cem -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_16_1011 -s 1011 -E linear -M tau-mdp -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_16_1011 -s 1011 -E linear -M rnn -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_16_1011 -s 1011 -E unicycle -M ours -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_16_1011 -s 1011 -E unicycle -M ours -i 16 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_16_1011 -s 1011 -E unicycle -M grad -i 16 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_16_1011 -s 1011 -E unicycle -M cem -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_16_1011 -s 1011 -E unicycle -M tau-mdp -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_16_1011 -s 1011 -E unicycle -M rnn -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_16_1011 -s 1011 -E panda -M ours -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_16_1011 -s 1011 -E panda -M ours -i 16 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_16_1011 -s 1011 -E panda -M grad -i 16 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_16_1011 -s 1011 -E panda -M cem -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_16_1011 -s 1011 -E panda -M tau-mdp -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_16_1011 -s 1011 -E panda -M rnn -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_16_1011 -s 1011 -E drone -M ours -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_16_1011 -s 1011 -E drone -M ours -i 16 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_16_1011 -s 1011 -E drone -M grad -i 16 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_16_1011 -s 1011 -E drone -M cem -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_16_1011 -s 1011 -E drone -M tau-mdp -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_16_1011 -s 1011 -E drone -M rnn -i 16 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_16_1011 -s 1011 -E ant -M ours -i 16 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_16_1011 -s 1011 -E ant -M ours -i 16 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_16_1011 -s 1011 -E ant -M cem -i 16 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_16_1011 -s 1011 -E ant -M tau-mdp -i 16 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_16_1011 -s 1011 -E ant -M rnn -i 16 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_16_1012 -s 1012 -E linear -M ours -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_16_1012 -s 1012 -E linear -M ours -i 16 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_16_1012 -s 1012 -E linear -M grad -i 16 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_16_1012 -s 1012 -E linear -M cem -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_16_1012 -s 1012 -E linear -M tau-mdp -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_16_1012 -s 1012 -E linear -M rnn -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_16_1012 -s 1012 -E unicycle -M ours -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_16_1012 -s 1012 -E unicycle -M ours -i 16 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_16_1012 -s 1012 -E unicycle -M grad -i 16 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_16_1012 -s 1012 -E unicycle -M cem -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_16_1012 -s 1012 -E unicycle -M tau-mdp -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_16_1012 -s 1012 -E unicycle -M rnn -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_16_1012 -s 1012 -E panda -M ours -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_16_1012 -s 1012 -E panda -M ours -i 16 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_16_1012 -s 1012 -E panda -M grad -i 16 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_16_1012 -s 1012 -E panda -M cem -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_16_1012 -s 1012 -E panda -M tau-mdp -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_16_1012 -s 1012 -E panda -M rnn -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_16_1012 -s 1012 -E drone -M ours -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_16_1012 -s 1012 -E drone -M ours -i 16 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_16_1012 -s 1012 -E drone -M grad -i 16 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_16_1012 -s 1012 -E drone -M cem -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_16_1012 -s 1012 -E drone -M tau-mdp -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_16_1012 -s 1012 -E drone -M rnn -i 16 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_16_1012 -s 1012 -E ant -M ours -i 16 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_16_1012 -s 1012 -E ant -M ours -i 16 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_16_1012 -s 1012 -E ant -M cem -i 16 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_16_1012 -s 1012 -E ant -M tau-mdp -i 16 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_16_1012 -s 1012 -E ant -M rnn -i 16 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_16_1013 -s 1013 -E linear -M ours -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_16_1013 -s 1013 -E linear -M ours -i 16 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_16_1013 -s 1013 -E linear -M grad -i 16 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_16_1013 -s 1013 -E linear -M cem -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_16_1013 -s 1013 -E linear -M tau-mdp -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_16_1013 -s 1013 -E linear -M rnn -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_16_1013 -s 1013 -E unicycle -M ours -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_16_1013 -s 1013 -E unicycle -M ours -i 16 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_16_1013 -s 1013 -E unicycle -M grad -i 16 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_16_1013 -s 1013 -E unicycle -M cem -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_16_1013 -s 1013 -E unicycle -M tau-mdp -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_16_1013 -s 1013 -E unicycle -M rnn -i 16 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_16_1013 -s 1013 -E panda -M ours -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_16_1013 -s 1013 -E panda -M ours -i 16 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_16_1013 -s 1013 -E panda -M grad -i 16 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_16_1013 -s 1013 -E panda -M cem -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_16_1013 -s 1013 -E panda -M tau-mdp -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_16_1013 -s 1013 -E panda -M rnn -i 16 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_16_1013 -s 1013 -E drone -M ours -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_16_1013 -s 1013 -E drone -M ours -i 16 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_16_1013 -s 1013 -E drone -M grad -i 16 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_16_1013 -s 1013 -E drone -M cem -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_16_1013 -s 1013 -E drone -M tau-mdp -i 16 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_16_1013 -s 1013 -E drone -M rnn -i 16 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_16_1013 -s 1013 -E ant -M ours -i 16 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_16_1013 -s 1013 -E ant -M ours -i 16 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_16_1013 -s 1013 -E ant -M cem -i 16 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_16_1013 -s 1013 -E ant -M tau-mdp -i 16 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_16_1013 -s 1013 -E ant -M rnn -i 16 -T 2000 --nt 200 --n_chunks 50


##### STL=17, 203 commands
python -m tgpo.train_tgpo -e axis_0lin_0ours_17_1007 -s 1007 -E linear -M ours -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_17_1007 -s 1007 -E linear -M ours -i 17 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_17_1007 -s 1007 -E linear -M grad -i 17 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_17_1007 -s 1007 -E linear -M cem -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_17_1007 -s 1007 -E linear -M tau-mdp -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_17_1007 -s 1007 -E linear -M rnn -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_17_1007 -s 1007 -E unicycle -M ours -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_17_1007 -s 1007 -E unicycle -M ours -i 17 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_17_1007 -s 1007 -E unicycle -M grad -i 17 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_17_1007 -s 1007 -E unicycle -M cem -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_17_1007 -s 1007 -E unicycle -M tau-mdp -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_17_1007 -s 1007 -E unicycle -M rnn -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_17_1007 -s 1007 -E panda -M ours -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_17_1007 -s 1007 -E panda -M ours -i 17 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_17_1007 -s 1007 -E panda -M grad -i 17 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_17_1007 -s 1007 -E panda -M cem -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_17_1007 -s 1007 -E panda -M tau-mdp -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_17_1007 -s 1007 -E panda -M rnn -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_17_1007 -s 1007 -E drone -M ours -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_17_1007 -s 1007 -E drone -M ours -i 17 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_17_1007 -s 1007 -E drone -M grad -i 17 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_17_1007 -s 1007 -E drone -M cem -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_17_1007 -s 1007 -E drone -M tau-mdp -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_17_1007 -s 1007 -E drone -M rnn -i 17 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_17_1007 -s 1007 -E ant -M ours -i 17 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_17_1007 -s 1007 -E ant -M ours -i 17 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_17_1007 -s 1007 -E ant -M cem -i 17 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_17_1007 -s 1007 -E ant -M tau-mdp -i 17 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_17_1007 -s 1007 -E ant -M rnn -i 17 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_17_1008 -s 1008 -E linear -M ours -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_17_1008 -s 1008 -E linear -M ours -i 17 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_17_1008 -s 1008 -E linear -M grad -i 17 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_17_1008 -s 1008 -E linear -M cem -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_17_1008 -s 1008 -E linear -M tau-mdp -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_17_1008 -s 1008 -E linear -M rnn -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_17_1008 -s 1008 -E unicycle -M ours -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_17_1008 -s 1008 -E unicycle -M ours -i 17 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_17_1008 -s 1008 -E unicycle -M grad -i 17 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_17_1008 -s 1008 -E unicycle -M cem -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_17_1008 -s 1008 -E unicycle -M tau-mdp -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_17_1008 -s 1008 -E unicycle -M rnn -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_17_1008 -s 1008 -E panda -M ours -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_17_1008 -s 1008 -E panda -M ours -i 17 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_17_1008 -s 1008 -E panda -M grad -i 17 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_17_1008 -s 1008 -E panda -M cem -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_17_1008 -s 1008 -E panda -M tau-mdp -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_17_1008 -s 1008 -E panda -M rnn -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_17_1008 -s 1008 -E drone -M ours -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_17_1008 -s 1008 -E drone -M ours -i 17 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_17_1008 -s 1008 -E drone -M grad -i 17 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_17_1008 -s 1008 -E drone -M cem -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_17_1008 -s 1008 -E drone -M tau-mdp -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_17_1008 -s 1008 -E drone -M rnn -i 17 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_17_1008 -s 1008 -E ant -M ours -i 17 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_17_1008 -s 1008 -E ant -M ours -i 17 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_17_1008 -s 1008 -E ant -M cem -i 17 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_17_1008 -s 1008 -E ant -M tau-mdp -i 17 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_17_1008 -s 1008 -E ant -M rnn -i 17 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_17_1009 -s 1009 -E linear -M ours -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_17_1009 -s 1009 -E linear -M ours -i 17 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_17_1009 -s 1009 -E linear -M grad -i 17 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_17_1009 -s 1009 -E linear -M cem -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_17_1009 -s 1009 -E linear -M tau-mdp -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_17_1009 -s 1009 -E linear -M rnn -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_17_1009 -s 1009 -E unicycle -M ours -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_17_1009 -s 1009 -E unicycle -M ours -i 17 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_17_1009 -s 1009 -E unicycle -M grad -i 17 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_17_1009 -s 1009 -E unicycle -M cem -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_17_1009 -s 1009 -E unicycle -M tau-mdp -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_17_1009 -s 1009 -E unicycle -M rnn -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_17_1009 -s 1009 -E panda -M ours -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_17_1009 -s 1009 -E panda -M ours -i 17 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_17_1009 -s 1009 -E panda -M grad -i 17 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_17_1009 -s 1009 -E panda -M cem -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_17_1009 -s 1009 -E panda -M tau-mdp -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_17_1009 -s 1009 -E panda -M rnn -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_17_1009 -s 1009 -E drone -M ours -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_17_1009 -s 1009 -E drone -M ours -i 17 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_17_1009 -s 1009 -E drone -M grad -i 17 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_17_1009 -s 1009 -E drone -M cem -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_17_1009 -s 1009 -E drone -M tau-mdp -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_17_1009 -s 1009 -E drone -M rnn -i 17 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_17_1009 -s 1009 -E ant -M ours -i 17 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_17_1009 -s 1009 -E ant -M ours -i 17 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_17_1009 -s 1009 -E ant -M cem -i 17 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_17_1009 -s 1009 -E ant -M tau-mdp -i 17 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_17_1009 -s 1009 -E ant -M rnn -i 17 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_17_1010 -s 1010 -E linear -M ours -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_17_1010 -s 1010 -E linear -M ours -i 17 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_17_1010 -s 1010 -E linear -M grad -i 17 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_17_1010 -s 1010 -E linear -M cem -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_17_1010 -s 1010 -E linear -M tau-mdp -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_17_1010 -s 1010 -E linear -M rnn -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_17_1010 -s 1010 -E unicycle -M ours -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_17_1010 -s 1010 -E unicycle -M ours -i 17 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_17_1010 -s 1010 -E unicycle -M grad -i 17 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_17_1010 -s 1010 -E unicycle -M cem -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_17_1010 -s 1010 -E unicycle -M tau-mdp -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_17_1010 -s 1010 -E unicycle -M rnn -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_17_1010 -s 1010 -E panda -M ours -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_17_1010 -s 1010 -E panda -M ours -i 17 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_17_1010 -s 1010 -E panda -M grad -i 17 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_17_1010 -s 1010 -E panda -M cem -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_17_1010 -s 1010 -E panda -M tau-mdp -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_17_1010 -s 1010 -E panda -M rnn -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_17_1010 -s 1010 -E drone -M ours -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_17_1010 -s 1010 -E drone -M ours -i 17 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_17_1010 -s 1010 -E drone -M grad -i 17 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_17_1010 -s 1010 -E drone -M cem -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_17_1010 -s 1010 -E drone -M tau-mdp -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_17_1010 -s 1010 -E drone -M rnn -i 17 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_17_1010 -s 1010 -E ant -M ours -i 17 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_17_1010 -s 1010 -E ant -M ours -i 17 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_17_1010 -s 1010 -E ant -M cem -i 17 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_17_1010 -s 1010 -E ant -M tau-mdp -i 17 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_17_1010 -s 1010 -E ant -M rnn -i 17 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_17_1011 -s 1011 -E linear -M ours -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_17_1011 -s 1011 -E linear -M ours -i 17 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_17_1011 -s 1011 -E linear -M grad -i 17 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_17_1011 -s 1011 -E linear -M cem -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_17_1011 -s 1011 -E linear -M tau-mdp -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_17_1011 -s 1011 -E linear -M rnn -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_17_1011 -s 1011 -E unicycle -M ours -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_17_1011 -s 1011 -E unicycle -M ours -i 17 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_17_1011 -s 1011 -E unicycle -M grad -i 17 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_17_1011 -s 1011 -E unicycle -M cem -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_17_1011 -s 1011 -E unicycle -M tau-mdp -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_17_1011 -s 1011 -E unicycle -M rnn -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_17_1011 -s 1011 -E panda -M ours -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_17_1011 -s 1011 -E panda -M ours -i 17 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_17_1011 -s 1011 -E panda -M grad -i 17 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_17_1011 -s 1011 -E panda -M cem -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_17_1011 -s 1011 -E panda -M tau-mdp -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_17_1011 -s 1011 -E panda -M rnn -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_17_1011 -s 1011 -E drone -M ours -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_17_1011 -s 1011 -E drone -M ours -i 17 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_17_1011 -s 1011 -E drone -M grad -i 17 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_17_1011 -s 1011 -E drone -M cem -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_17_1011 -s 1011 -E drone -M tau-mdp -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_17_1011 -s 1011 -E drone -M rnn -i 17 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_17_1011 -s 1011 -E ant -M ours -i 17 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_17_1011 -s 1011 -E ant -M ours -i 17 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_17_1011 -s 1011 -E ant -M cem -i 17 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_17_1011 -s 1011 -E ant -M tau-mdp -i 17 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_17_1011 -s 1011 -E ant -M rnn -i 17 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_17_1012 -s 1012 -E linear -M ours -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_17_1012 -s 1012 -E linear -M ours -i 17 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_17_1012 -s 1012 -E linear -M grad -i 17 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_17_1012 -s 1012 -E linear -M cem -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_17_1012 -s 1012 -E linear -M tau-mdp -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_17_1012 -s 1012 -E linear -M rnn -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_17_1012 -s 1012 -E unicycle -M ours -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_17_1012 -s 1012 -E unicycle -M ours -i 17 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_17_1012 -s 1012 -E unicycle -M grad -i 17 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_17_1012 -s 1012 -E unicycle -M cem -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_17_1012 -s 1012 -E unicycle -M tau-mdp -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_17_1012 -s 1012 -E unicycle -M rnn -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_17_1012 -s 1012 -E panda -M ours -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_17_1012 -s 1012 -E panda -M ours -i 17 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_17_1012 -s 1012 -E panda -M grad -i 17 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_17_1012 -s 1012 -E panda -M cem -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_17_1012 -s 1012 -E panda -M tau-mdp -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_17_1012 -s 1012 -E panda -M rnn -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_17_1012 -s 1012 -E drone -M ours -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_17_1012 -s 1012 -E drone -M ours -i 17 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_17_1012 -s 1012 -E drone -M grad -i 17 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_17_1012 -s 1012 -E drone -M cem -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_17_1012 -s 1012 -E drone -M tau-mdp -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_17_1012 -s 1012 -E drone -M rnn -i 17 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_17_1012 -s 1012 -E ant -M ours -i 17 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_17_1012 -s 1012 -E ant -M ours -i 17 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_17_1012 -s 1012 -E ant -M cem -i 17 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_17_1012 -s 1012 -E ant -M tau-mdp -i 17 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_17_1012 -s 1012 -E ant -M rnn -i 17 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_17_1013 -s 1013 -E linear -M ours -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_17_1013 -s 1013 -E linear -M ours -i 17 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_17_1013 -s 1013 -E linear -M grad -i 17 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_17_1013 -s 1013 -E linear -M cem -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_17_1013 -s 1013 -E linear -M tau-mdp -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_17_1013 -s 1013 -E linear -M rnn -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_17_1013 -s 1013 -E unicycle -M ours -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_17_1013 -s 1013 -E unicycle -M ours -i 17 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_17_1013 -s 1013 -E unicycle -M grad -i 17 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_17_1013 -s 1013 -E unicycle -M cem -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_17_1013 -s 1013 -E unicycle -M tau-mdp -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_17_1013 -s 1013 -E unicycle -M rnn -i 17 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_17_1013 -s 1013 -E panda -M ours -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_17_1013 -s 1013 -E panda -M ours -i 17 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_17_1013 -s 1013 -E panda -M grad -i 17 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_17_1013 -s 1013 -E panda -M cem -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_17_1013 -s 1013 -E panda -M tau-mdp -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_17_1013 -s 1013 -E panda -M rnn -i 17 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_17_1013 -s 1013 -E drone -M ours -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_17_1013 -s 1013 -E drone -M ours -i 17 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_17_1013 -s 1013 -E drone -M grad -i 17 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_17_1013 -s 1013 -E drone -M cem -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_17_1013 -s 1013 -E drone -M tau-mdp -i 17 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_17_1013 -s 1013 -E drone -M rnn -i 17 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_17_1013 -s 1013 -E ant -M ours -i 17 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_17_1013 -s 1013 -E ant -M ours -i 17 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_17_1013 -s 1013 -E ant -M cem -i 17 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_17_1013 -s 1013 -E ant -M tau-mdp -i 17 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_17_1013 -s 1013 -E ant -M rnn -i 17 -T 2000 --nt 200 --n_chunks 50


##### STL=18, 238 commands
python -m tgpo.train_tgpo -e axis_0lin_0ours_18_1007 -s 1007 -E linear -M ours -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_18_1007 -s 1007 -E linear -M ours -i 18 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_18_1007 -s 1007 -E linear -M grad -i 18 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_18_1007 -s 1007 -E linear -M cem -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_18_1007 -s 1007 -E linear -M tau-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_18_1007 -s 1007 -E linear -M f-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_18_1007 -s 1007 -E linear -M rnn -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_18_1007 -s 1007 -E unicycle -M ours -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_18_1007 -s 1007 -E unicycle -M ours -i 18 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_18_1007 -s 1007 -E unicycle -M grad -i 18 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_18_1007 -s 1007 -E unicycle -M cem -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_18_1007 -s 1007 -E unicycle -M tau-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_18_1007 -s 1007 -E unicycle -M f-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_18_1007 -s 1007 -E unicycle -M rnn -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_18_1007 -s 1007 -E panda -M ours -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_18_1007 -s 1007 -E panda -M ours -i 18 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_18_1007 -s 1007 -E panda -M grad -i 18 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_18_1007 -s 1007 -E panda -M cem -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_18_1007 -s 1007 -E panda -M tau-mdp -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_18_1007 -s 1007 -E panda -M f-mdp -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_18_1007 -s 1007 -E panda -M rnn -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_18_1007 -s 1007 -E drone -M ours -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_18_1007 -s 1007 -E drone -M ours -i 18 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_18_1007 -s 1007 -E drone -M grad -i 18 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_18_1007 -s 1007 -E drone -M cem -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_18_1007 -s 1007 -E drone -M tau-mdp -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_18_1007 -s 1007 -E drone -M f-mdp -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_18_1007 -s 1007 -E drone -M rnn -i 18 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_18_1007 -s 1007 -E ant -M ours -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_18_1007 -s 1007 -E ant -M ours -i 18 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_18_1007 -s 1007 -E ant -M cem -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_18_1007 -s 1007 -E ant -M tau-mdp -i 18 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_18_1007 -s 1007 -E ant -M f-mdp -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_18_1007 -s 1007 -E ant -M rnn -i 18 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_18_1008 -s 1008 -E linear -M ours -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_18_1008 -s 1008 -E linear -M ours -i 18 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_18_1008 -s 1008 -E linear -M grad -i 18 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_18_1008 -s 1008 -E linear -M cem -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_18_1008 -s 1008 -E linear -M tau-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_18_1008 -s 1008 -E linear -M f-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_18_1008 -s 1008 -E linear -M rnn -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_18_1008 -s 1008 -E unicycle -M ours -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_18_1008 -s 1008 -E unicycle -M ours -i 18 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_18_1008 -s 1008 -E unicycle -M grad -i 18 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_18_1008 -s 1008 -E unicycle -M cem -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_18_1008 -s 1008 -E unicycle -M tau-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_18_1008 -s 1008 -E unicycle -M f-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_18_1008 -s 1008 -E unicycle -M rnn -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_18_1008 -s 1008 -E panda -M ours -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_18_1008 -s 1008 -E panda -M ours -i 18 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_18_1008 -s 1008 -E panda -M grad -i 18 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_18_1008 -s 1008 -E panda -M cem -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_18_1008 -s 1008 -E panda -M tau-mdp -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_18_1008 -s 1008 -E panda -M f-mdp -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_18_1008 -s 1008 -E panda -M rnn -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_18_1008 -s 1008 -E drone -M ours -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_18_1008 -s 1008 -E drone -M ours -i 18 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_18_1008 -s 1008 -E drone -M grad -i 18 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_18_1008 -s 1008 -E drone -M cem -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_18_1008 -s 1008 -E drone -M tau-mdp -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_18_1008 -s 1008 -E drone -M f-mdp -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_18_1008 -s 1008 -E drone -M rnn -i 18 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_18_1008 -s 1008 -E ant -M ours -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_18_1008 -s 1008 -E ant -M ours -i 18 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_18_1008 -s 1008 -E ant -M cem -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_18_1008 -s 1008 -E ant -M tau-mdp -i 18 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_18_1008 -s 1008 -E ant -M f-mdp -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_18_1008 -s 1008 -E ant -M rnn -i 18 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_18_1009 -s 1009 -E linear -M ours -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_18_1009 -s 1009 -E linear -M ours -i 18 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_18_1009 -s 1009 -E linear -M grad -i 18 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_18_1009 -s 1009 -E linear -M cem -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_18_1009 -s 1009 -E linear -M tau-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_18_1009 -s 1009 -E linear -M f-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_18_1009 -s 1009 -E linear -M rnn -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_18_1009 -s 1009 -E unicycle -M ours -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_18_1009 -s 1009 -E unicycle -M ours -i 18 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_18_1009 -s 1009 -E unicycle -M grad -i 18 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_18_1009 -s 1009 -E unicycle -M cem -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_18_1009 -s 1009 -E unicycle -M tau-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_18_1009 -s 1009 -E unicycle -M f-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_18_1009 -s 1009 -E unicycle -M rnn -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_18_1009 -s 1009 -E panda -M ours -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_18_1009 -s 1009 -E panda -M ours -i 18 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_18_1009 -s 1009 -E panda -M grad -i 18 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_18_1009 -s 1009 -E panda -M cem -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_18_1009 -s 1009 -E panda -M tau-mdp -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_18_1009 -s 1009 -E panda -M f-mdp -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_18_1009 -s 1009 -E panda -M rnn -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_18_1009 -s 1009 -E drone -M ours -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_18_1009 -s 1009 -E drone -M ours -i 18 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_18_1009 -s 1009 -E drone -M grad -i 18 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_18_1009 -s 1009 -E drone -M cem -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_18_1009 -s 1009 -E drone -M tau-mdp -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_18_1009 -s 1009 -E drone -M f-mdp -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_18_1009 -s 1009 -E drone -M rnn -i 18 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_18_1009 -s 1009 -E ant -M ours -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_18_1009 -s 1009 -E ant -M ours -i 18 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_18_1009 -s 1009 -E ant -M cem -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_18_1009 -s 1009 -E ant -M tau-mdp -i 18 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_18_1009 -s 1009 -E ant -M f-mdp -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_18_1009 -s 1009 -E ant -M rnn -i 18 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_18_1010 -s 1010 -E linear -M ours -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_18_1010 -s 1010 -E linear -M ours -i 18 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_18_1010 -s 1010 -E linear -M grad -i 18 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_18_1010 -s 1010 -E linear -M cem -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_18_1010 -s 1010 -E linear -M tau-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_18_1010 -s 1010 -E linear -M f-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_18_1010 -s 1010 -E linear -M rnn -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_18_1010 -s 1010 -E unicycle -M ours -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_18_1010 -s 1010 -E unicycle -M ours -i 18 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_18_1010 -s 1010 -E unicycle -M grad -i 18 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_18_1010 -s 1010 -E unicycle -M cem -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_18_1010 -s 1010 -E unicycle -M tau-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_18_1010 -s 1010 -E unicycle -M f-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_18_1010 -s 1010 -E unicycle -M rnn -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_18_1010 -s 1010 -E panda -M ours -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_18_1010 -s 1010 -E panda -M ours -i 18 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_18_1010 -s 1010 -E panda -M grad -i 18 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_18_1010 -s 1010 -E panda -M cem -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_18_1010 -s 1010 -E panda -M tau-mdp -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_18_1010 -s 1010 -E panda -M f-mdp -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_18_1010 -s 1010 -E panda -M rnn -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_18_1010 -s 1010 -E drone -M ours -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_18_1010 -s 1010 -E drone -M ours -i 18 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_18_1010 -s 1010 -E drone -M grad -i 18 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_18_1010 -s 1010 -E drone -M cem -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_18_1010 -s 1010 -E drone -M tau-mdp -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_18_1010 -s 1010 -E drone -M f-mdp -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_18_1010 -s 1010 -E drone -M rnn -i 18 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_18_1010 -s 1010 -E ant -M ours -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_18_1010 -s 1010 -E ant -M ours -i 18 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_18_1010 -s 1010 -E ant -M cem -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_18_1010 -s 1010 -E ant -M tau-mdp -i 18 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_18_1010 -s 1010 -E ant -M f-mdp -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_18_1010 -s 1010 -E ant -M rnn -i 18 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_18_1011 -s 1011 -E linear -M ours -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_18_1011 -s 1011 -E linear -M ours -i 18 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_18_1011 -s 1011 -E linear -M grad -i 18 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_18_1011 -s 1011 -E linear -M cem -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_18_1011 -s 1011 -E linear -M tau-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_18_1011 -s 1011 -E linear -M f-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_18_1011 -s 1011 -E linear -M rnn -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_18_1011 -s 1011 -E unicycle -M ours -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_18_1011 -s 1011 -E unicycle -M ours -i 18 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_18_1011 -s 1011 -E unicycle -M grad -i 18 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_18_1011 -s 1011 -E unicycle -M cem -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_18_1011 -s 1011 -E unicycle -M tau-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_18_1011 -s 1011 -E unicycle -M f-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_18_1011 -s 1011 -E unicycle -M rnn -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_18_1011 -s 1011 -E panda -M ours -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_18_1011 -s 1011 -E panda -M ours -i 18 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_18_1011 -s 1011 -E panda -M grad -i 18 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_18_1011 -s 1011 -E panda -M cem -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_18_1011 -s 1011 -E panda -M tau-mdp -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_18_1011 -s 1011 -E panda -M f-mdp -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_18_1011 -s 1011 -E panda -M rnn -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_18_1011 -s 1011 -E drone -M ours -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_18_1011 -s 1011 -E drone -M ours -i 18 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_18_1011 -s 1011 -E drone -M grad -i 18 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_18_1011 -s 1011 -E drone -M cem -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_18_1011 -s 1011 -E drone -M tau-mdp -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_18_1011 -s 1011 -E drone -M f-mdp -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_18_1011 -s 1011 -E drone -M rnn -i 18 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_18_1011 -s 1011 -E ant -M ours -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_18_1011 -s 1011 -E ant -M ours -i 18 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_18_1011 -s 1011 -E ant -M cem -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_18_1011 -s 1011 -E ant -M tau-mdp -i 18 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_18_1011 -s 1011 -E ant -M f-mdp -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_18_1011 -s 1011 -E ant -M rnn -i 18 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_18_1012 -s 1012 -E linear -M ours -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_18_1012 -s 1012 -E linear -M ours -i 18 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_18_1012 -s 1012 -E linear -M grad -i 18 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_18_1012 -s 1012 -E linear -M cem -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_18_1012 -s 1012 -E linear -M tau-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_18_1012 -s 1012 -E linear -M f-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_18_1012 -s 1012 -E linear -M rnn -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_18_1012 -s 1012 -E unicycle -M ours -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_18_1012 -s 1012 -E unicycle -M ours -i 18 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_18_1012 -s 1012 -E unicycle -M grad -i 18 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_18_1012 -s 1012 -E unicycle -M cem -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_18_1012 -s 1012 -E unicycle -M tau-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_18_1012 -s 1012 -E unicycle -M f-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_18_1012 -s 1012 -E unicycle -M rnn -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_18_1012 -s 1012 -E panda -M ours -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_18_1012 -s 1012 -E panda -M ours -i 18 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_18_1012 -s 1012 -E panda -M grad -i 18 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_18_1012 -s 1012 -E panda -M cem -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_18_1012 -s 1012 -E panda -M tau-mdp -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_18_1012 -s 1012 -E panda -M f-mdp -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_18_1012 -s 1012 -E panda -M rnn -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_18_1012 -s 1012 -E drone -M ours -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_18_1012 -s 1012 -E drone -M ours -i 18 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_18_1012 -s 1012 -E drone -M grad -i 18 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_18_1012 -s 1012 -E drone -M cem -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_18_1012 -s 1012 -E drone -M tau-mdp -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_18_1012 -s 1012 -E drone -M f-mdp -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_18_1012 -s 1012 -E drone -M rnn -i 18 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_18_1012 -s 1012 -E ant -M ours -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_18_1012 -s 1012 -E ant -M ours -i 18 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_18_1012 -s 1012 -E ant -M cem -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_18_1012 -s 1012 -E ant -M tau-mdp -i 18 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_18_1012 -s 1012 -E ant -M f-mdp -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_18_1012 -s 1012 -E ant -M rnn -i 18 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_18_1013 -s 1013 -E linear -M ours -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_18_1013 -s 1013 -E linear -M ours -i 18 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_18_1013 -s 1013 -E linear -M grad -i 18 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_18_1013 -s 1013 -E linear -M cem -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_18_1013 -s 1013 -E linear -M tau-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_18_1013 -s 1013 -E linear -M f-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_18_1013 -s 1013 -E linear -M rnn -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_18_1013 -s 1013 -E unicycle -M ours -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_18_1013 -s 1013 -E unicycle -M ours -i 18 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_18_1013 -s 1013 -E unicycle -M grad -i 18 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_18_1013 -s 1013 -E unicycle -M cem -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_18_1013 -s 1013 -E unicycle -M tau-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_18_1013 -s 1013 -E unicycle -M f-mdp -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_18_1013 -s 1013 -E unicycle -M rnn -i 18 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_18_1013 -s 1013 -E panda -M ours -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_18_1013 -s 1013 -E panda -M ours -i 18 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_18_1013 -s 1013 -E panda -M grad -i 18 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_18_1013 -s 1013 -E panda -M cem -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_18_1013 -s 1013 -E panda -M tau-mdp -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_18_1013 -s 1013 -E panda -M f-mdp -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_18_1013 -s 1013 -E panda -M rnn -i 18 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_18_1013 -s 1013 -E drone -M ours -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_18_1013 -s 1013 -E drone -M ours -i 18 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_18_1013 -s 1013 -E drone -M grad -i 18 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_18_1013 -s 1013 -E drone -M cem -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_18_1013 -s 1013 -E drone -M tau-mdp -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_18_1013 -s 1013 -E drone -M f-mdp -i 18 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_18_1013 -s 1013 -E drone -M rnn -i 18 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_18_1013 -s 1013 -E ant -M ours -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_18_1013 -s 1013 -E ant -M ours -i 18 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_18_1013 -s 1013 -E ant -M cem -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_18_1013 -s 1013 -E ant -M tau-mdp -i 18 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_18_1013 -s 1013 -E ant -M f-mdp -i 18 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_18_1013 -s 1013 -E ant -M rnn -i 18 -T 2000 --nt 200 --n_chunks 50


##### STL=19, 238 commands
python -m tgpo.train_tgpo -e axis_0lin_0ours_19_1007 -s 1007 -E linear -M ours -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_19_1007 -s 1007 -E linear -M ours -i 19 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_19_1007 -s 1007 -E linear -M grad -i 19 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_19_1007 -s 1007 -E linear -M cem -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_19_1007 -s 1007 -E linear -M tau-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_19_1007 -s 1007 -E linear -M f-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_19_1007 -s 1007 -E linear -M rnn -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_19_1007 -s 1007 -E unicycle -M ours -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_19_1007 -s 1007 -E unicycle -M ours -i 19 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_19_1007 -s 1007 -E unicycle -M grad -i 19 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_19_1007 -s 1007 -E unicycle -M cem -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_19_1007 -s 1007 -E unicycle -M tau-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_19_1007 -s 1007 -E unicycle -M f-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_19_1007 -s 1007 -E unicycle -M rnn -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_19_1007 -s 1007 -E panda -M ours -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_19_1007 -s 1007 -E panda -M ours -i 19 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_19_1007 -s 1007 -E panda -M grad -i 19 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_19_1007 -s 1007 -E panda -M cem -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_19_1007 -s 1007 -E panda -M tau-mdp -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_19_1007 -s 1007 -E panda -M f-mdp -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_19_1007 -s 1007 -E panda -M rnn -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_19_1007 -s 1007 -E drone -M ours -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_19_1007 -s 1007 -E drone -M ours -i 19 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_19_1007 -s 1007 -E drone -M grad -i 19 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_19_1007 -s 1007 -E drone -M cem -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_19_1007 -s 1007 -E drone -M tau-mdp -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_19_1007 -s 1007 -E drone -M f-mdp -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_19_1007 -s 1007 -E drone -M rnn -i 19 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_19_1007 -s 1007 -E ant -M ours -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_19_1007 -s 1007 -E ant -M ours -i 19 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_19_1007 -s 1007 -E ant -M cem -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_19_1007 -s 1007 -E ant -M tau-mdp -i 19 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_19_1007 -s 1007 -E ant -M f-mdp -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_19_1007 -s 1007 -E ant -M rnn -i 19 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_19_1008 -s 1008 -E linear -M ours -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_19_1008 -s 1008 -E linear -M ours -i 19 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_19_1008 -s 1008 -E linear -M grad -i 19 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_19_1008 -s 1008 -E linear -M cem -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_19_1008 -s 1008 -E linear -M tau-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_19_1008 -s 1008 -E linear -M f-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_19_1008 -s 1008 -E linear -M rnn -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_19_1008 -s 1008 -E unicycle -M ours -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_19_1008 -s 1008 -E unicycle -M ours -i 19 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_19_1008 -s 1008 -E unicycle -M grad -i 19 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_19_1008 -s 1008 -E unicycle -M cem -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_19_1008 -s 1008 -E unicycle -M tau-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_19_1008 -s 1008 -E unicycle -M f-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_19_1008 -s 1008 -E unicycle -M rnn -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_19_1008 -s 1008 -E panda -M ours -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_19_1008 -s 1008 -E panda -M ours -i 19 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_19_1008 -s 1008 -E panda -M grad -i 19 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_19_1008 -s 1008 -E panda -M cem -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_19_1008 -s 1008 -E panda -M tau-mdp -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_19_1008 -s 1008 -E panda -M f-mdp -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_19_1008 -s 1008 -E panda -M rnn -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_19_1008 -s 1008 -E drone -M ours -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_19_1008 -s 1008 -E drone -M ours -i 19 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_19_1008 -s 1008 -E drone -M grad -i 19 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_19_1008 -s 1008 -E drone -M cem -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_19_1008 -s 1008 -E drone -M tau-mdp -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_19_1008 -s 1008 -E drone -M f-mdp -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_19_1008 -s 1008 -E drone -M rnn -i 19 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_19_1008 -s 1008 -E ant -M ours -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_19_1008 -s 1008 -E ant -M ours -i 19 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_19_1008 -s 1008 -E ant -M cem -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_19_1008 -s 1008 -E ant -M tau-mdp -i 19 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_19_1008 -s 1008 -E ant -M f-mdp -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_19_1008 -s 1008 -E ant -M rnn -i 19 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_19_1009 -s 1009 -E linear -M ours -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_19_1009 -s 1009 -E linear -M ours -i 19 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_19_1009 -s 1009 -E linear -M grad -i 19 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_19_1009 -s 1009 -E linear -M cem -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_19_1009 -s 1009 -E linear -M tau-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_19_1009 -s 1009 -E linear -M f-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_19_1009 -s 1009 -E linear -M rnn -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_19_1009 -s 1009 -E unicycle -M ours -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_19_1009 -s 1009 -E unicycle -M ours -i 19 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_19_1009 -s 1009 -E unicycle -M grad -i 19 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_19_1009 -s 1009 -E unicycle -M cem -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_19_1009 -s 1009 -E unicycle -M tau-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_19_1009 -s 1009 -E unicycle -M f-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_19_1009 -s 1009 -E unicycle -M rnn -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_19_1009 -s 1009 -E panda -M ours -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_19_1009 -s 1009 -E panda -M ours -i 19 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_19_1009 -s 1009 -E panda -M grad -i 19 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_19_1009 -s 1009 -E panda -M cem -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_19_1009 -s 1009 -E panda -M tau-mdp -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_19_1009 -s 1009 -E panda -M f-mdp -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_19_1009 -s 1009 -E panda -M rnn -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_19_1009 -s 1009 -E drone -M ours -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_19_1009 -s 1009 -E drone -M ours -i 19 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_19_1009 -s 1009 -E drone -M grad -i 19 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_19_1009 -s 1009 -E drone -M cem -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_19_1009 -s 1009 -E drone -M tau-mdp -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_19_1009 -s 1009 -E drone -M f-mdp -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_19_1009 -s 1009 -E drone -M rnn -i 19 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_19_1009 -s 1009 -E ant -M ours -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_19_1009 -s 1009 -E ant -M ours -i 19 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_19_1009 -s 1009 -E ant -M cem -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_19_1009 -s 1009 -E ant -M tau-mdp -i 19 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_19_1009 -s 1009 -E ant -M f-mdp -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_19_1009 -s 1009 -E ant -M rnn -i 19 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_19_1010 -s 1010 -E linear -M ours -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_19_1010 -s 1010 -E linear -M ours -i 19 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_19_1010 -s 1010 -E linear -M grad -i 19 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_19_1010 -s 1010 -E linear -M cem -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_19_1010 -s 1010 -E linear -M tau-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_19_1010 -s 1010 -E linear -M f-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_19_1010 -s 1010 -E linear -M rnn -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_19_1010 -s 1010 -E unicycle -M ours -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_19_1010 -s 1010 -E unicycle -M ours -i 19 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_19_1010 -s 1010 -E unicycle -M grad -i 19 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_19_1010 -s 1010 -E unicycle -M cem -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_19_1010 -s 1010 -E unicycle -M tau-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_19_1010 -s 1010 -E unicycle -M f-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_19_1010 -s 1010 -E unicycle -M rnn -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_19_1010 -s 1010 -E panda -M ours -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_19_1010 -s 1010 -E panda -M ours -i 19 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_19_1010 -s 1010 -E panda -M grad -i 19 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_19_1010 -s 1010 -E panda -M cem -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_19_1010 -s 1010 -E panda -M tau-mdp -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_19_1010 -s 1010 -E panda -M f-mdp -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_19_1010 -s 1010 -E panda -M rnn -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_19_1010 -s 1010 -E drone -M ours -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_19_1010 -s 1010 -E drone -M ours -i 19 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_19_1010 -s 1010 -E drone -M grad -i 19 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_19_1010 -s 1010 -E drone -M cem -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_19_1010 -s 1010 -E drone -M tau-mdp -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_19_1010 -s 1010 -E drone -M f-mdp -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_19_1010 -s 1010 -E drone -M rnn -i 19 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_19_1010 -s 1010 -E ant -M ours -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_19_1010 -s 1010 -E ant -M ours -i 19 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_19_1010 -s 1010 -E ant -M cem -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_19_1010 -s 1010 -E ant -M tau-mdp -i 19 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_19_1010 -s 1010 -E ant -M f-mdp -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_19_1010 -s 1010 -E ant -M rnn -i 19 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_19_1011 -s 1011 -E linear -M ours -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_19_1011 -s 1011 -E linear -M ours -i 19 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_19_1011 -s 1011 -E linear -M grad -i 19 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_19_1011 -s 1011 -E linear -M cem -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_19_1011 -s 1011 -E linear -M tau-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_19_1011 -s 1011 -E linear -M f-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_19_1011 -s 1011 -E linear -M rnn -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_19_1011 -s 1011 -E unicycle -M ours -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_19_1011 -s 1011 -E unicycle -M ours -i 19 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_19_1011 -s 1011 -E unicycle -M grad -i 19 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_19_1011 -s 1011 -E unicycle -M cem -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_19_1011 -s 1011 -E unicycle -M tau-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_19_1011 -s 1011 -E unicycle -M f-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_19_1011 -s 1011 -E unicycle -M rnn -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_19_1011 -s 1011 -E panda -M ours -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_19_1011 -s 1011 -E panda -M ours -i 19 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_19_1011 -s 1011 -E panda -M grad -i 19 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_19_1011 -s 1011 -E panda -M cem -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_19_1011 -s 1011 -E panda -M tau-mdp -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_19_1011 -s 1011 -E panda -M f-mdp -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_19_1011 -s 1011 -E panda -M rnn -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_19_1011 -s 1011 -E drone -M ours -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_19_1011 -s 1011 -E drone -M ours -i 19 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_19_1011 -s 1011 -E drone -M grad -i 19 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_19_1011 -s 1011 -E drone -M cem -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_19_1011 -s 1011 -E drone -M tau-mdp -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_19_1011 -s 1011 -E drone -M f-mdp -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_19_1011 -s 1011 -E drone -M rnn -i 19 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_19_1011 -s 1011 -E ant -M ours -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_19_1011 -s 1011 -E ant -M ours -i 19 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_19_1011 -s 1011 -E ant -M cem -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_19_1011 -s 1011 -E ant -M tau-mdp -i 19 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_19_1011 -s 1011 -E ant -M f-mdp -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_19_1011 -s 1011 -E ant -M rnn -i 19 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_19_1012 -s 1012 -E linear -M ours -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_19_1012 -s 1012 -E linear -M ours -i 19 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_19_1012 -s 1012 -E linear -M grad -i 19 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_19_1012 -s 1012 -E linear -M cem -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_19_1012 -s 1012 -E linear -M tau-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_19_1012 -s 1012 -E linear -M f-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_19_1012 -s 1012 -E linear -M rnn -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_19_1012 -s 1012 -E unicycle -M ours -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_19_1012 -s 1012 -E unicycle -M ours -i 19 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_19_1012 -s 1012 -E unicycle -M grad -i 19 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_19_1012 -s 1012 -E unicycle -M cem -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_19_1012 -s 1012 -E unicycle -M tau-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_19_1012 -s 1012 -E unicycle -M f-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_19_1012 -s 1012 -E unicycle -M rnn -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_19_1012 -s 1012 -E panda -M ours -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_19_1012 -s 1012 -E panda -M ours -i 19 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_19_1012 -s 1012 -E panda -M grad -i 19 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_19_1012 -s 1012 -E panda -M cem -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_19_1012 -s 1012 -E panda -M tau-mdp -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_19_1012 -s 1012 -E panda -M f-mdp -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_19_1012 -s 1012 -E panda -M rnn -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_19_1012 -s 1012 -E drone -M ours -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_19_1012 -s 1012 -E drone -M ours -i 19 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_19_1012 -s 1012 -E drone -M grad -i 19 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_19_1012 -s 1012 -E drone -M cem -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_19_1012 -s 1012 -E drone -M tau-mdp -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_19_1012 -s 1012 -E drone -M f-mdp -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_19_1012 -s 1012 -E drone -M rnn -i 19 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_19_1012 -s 1012 -E ant -M ours -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_19_1012 -s 1012 -E ant -M ours -i 19 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_19_1012 -s 1012 -E ant -M cem -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_19_1012 -s 1012 -E ant -M tau-mdp -i 19 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_19_1012 -s 1012 -E ant -M f-mdp -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_19_1012 -s 1012 -E ant -M rnn -i 19 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_19_1013 -s 1013 -E linear -M ours -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_19_1013 -s 1013 -E linear -M ours -i 19 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_19_1013 -s 1013 -E linear -M grad -i 19 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_19_1013 -s 1013 -E linear -M cem -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_19_1013 -s 1013 -E linear -M tau-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_19_1013 -s 1013 -E linear -M f-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_19_1013 -s 1013 -E linear -M rnn -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_19_1013 -s 1013 -E unicycle -M ours -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_19_1013 -s 1013 -E unicycle -M ours -i 19 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_19_1013 -s 1013 -E unicycle -M grad -i 19 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_19_1013 -s 1013 -E unicycle -M cem -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_19_1013 -s 1013 -E unicycle -M tau-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_19_1013 -s 1013 -E unicycle -M f-mdp -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_19_1013 -s 1013 -E unicycle -M rnn -i 19 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_19_1013 -s 1013 -E panda -M ours -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_19_1013 -s 1013 -E panda -M ours -i 19 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_19_1013 -s 1013 -E panda -M grad -i 19 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_19_1013 -s 1013 -E panda -M cem -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_19_1013 -s 1013 -E panda -M tau-mdp -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_19_1013 -s 1013 -E panda -M f-mdp -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_19_1013 -s 1013 -E panda -M rnn -i 19 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_19_1013 -s 1013 -E drone -M ours -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_19_1013 -s 1013 -E drone -M ours -i 19 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_19_1013 -s 1013 -E drone -M grad -i 19 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_19_1013 -s 1013 -E drone -M cem -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_19_1013 -s 1013 -E drone -M tau-mdp -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_19_1013 -s 1013 -E drone -M f-mdp -i 19 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_19_1013 -s 1013 -E drone -M rnn -i 19 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_19_1013 -s 1013 -E ant -M ours -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_19_1013 -s 1013 -E ant -M ours -i 19 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_19_1013 -s 1013 -E ant -M cem -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_19_1013 -s 1013 -E ant -M tau-mdp -i 19 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_19_1013 -s 1013 -E ant -M f-mdp -i 19 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_19_1013 -s 1013 -E ant -M rnn -i 19 -T 2000 --nt 200 --n_chunks 50


##### STL=20, 238 commands
python -m tgpo.train_tgpo -e axis_0lin_0ours_20_1007 -s 1007 -E linear -M ours -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_20_1007 -s 1007 -E linear -M ours -i 20 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_20_1007 -s 1007 -E linear -M grad -i 20 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_20_1007 -s 1007 -E linear -M cem -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_20_1007 -s 1007 -E linear -M tau-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_20_1007 -s 1007 -E linear -M f-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_20_1007 -s 1007 -E linear -M rnn -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_20_1007 -s 1007 -E unicycle -M ours -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_20_1007 -s 1007 -E unicycle -M ours -i 20 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_20_1007 -s 1007 -E unicycle -M grad -i 20 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_20_1007 -s 1007 -E unicycle -M cem -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_20_1007 -s 1007 -E unicycle -M tau-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_20_1007 -s 1007 -E unicycle -M f-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_20_1007 -s 1007 -E unicycle -M rnn -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_20_1007 -s 1007 -E panda -M ours -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_20_1007 -s 1007 -E panda -M ours -i 20 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_20_1007 -s 1007 -E panda -M grad -i 20 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_20_1007 -s 1007 -E panda -M cem -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_20_1007 -s 1007 -E panda -M tau-mdp -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_20_1007 -s 1007 -E panda -M f-mdp -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_20_1007 -s 1007 -E panda -M rnn -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_20_1007 -s 1007 -E drone -M ours -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_20_1007 -s 1007 -E drone -M ours -i 20 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_20_1007 -s 1007 -E drone -M grad -i 20 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_20_1007 -s 1007 -E drone -M cem -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_20_1007 -s 1007 -E drone -M tau-mdp -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_20_1007 -s 1007 -E drone -M f-mdp -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_20_1007 -s 1007 -E drone -M rnn -i 20 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_20_1007 -s 1007 -E ant -M ours -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_20_1007 -s 1007 -E ant -M ours -i 20 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_20_1007 -s 1007 -E ant -M cem -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_20_1007 -s 1007 -E ant -M tau-mdp -i 20 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_20_1007 -s 1007 -E ant -M f-mdp -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_20_1007 -s 1007 -E ant -M rnn -i 20 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_20_1008 -s 1008 -E linear -M ours -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_20_1008 -s 1008 -E linear -M ours -i 20 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_20_1008 -s 1008 -E linear -M grad -i 20 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_20_1008 -s 1008 -E linear -M cem -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_20_1008 -s 1008 -E linear -M tau-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_20_1008 -s 1008 -E linear -M f-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_20_1008 -s 1008 -E linear -M rnn -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_20_1008 -s 1008 -E unicycle -M ours -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_20_1008 -s 1008 -E unicycle -M ours -i 20 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_20_1008 -s 1008 -E unicycle -M grad -i 20 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_20_1008 -s 1008 -E unicycle -M cem -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_20_1008 -s 1008 -E unicycle -M tau-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_20_1008 -s 1008 -E unicycle -M f-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_20_1008 -s 1008 -E unicycle -M rnn -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_20_1008 -s 1008 -E panda -M ours -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_20_1008 -s 1008 -E panda -M ours -i 20 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_20_1008 -s 1008 -E panda -M grad -i 20 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_20_1008 -s 1008 -E panda -M cem -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_20_1008 -s 1008 -E panda -M tau-mdp -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_20_1008 -s 1008 -E panda -M f-mdp -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_20_1008 -s 1008 -E panda -M rnn -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_20_1008 -s 1008 -E drone -M ours -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_20_1008 -s 1008 -E drone -M ours -i 20 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_20_1008 -s 1008 -E drone -M grad -i 20 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_20_1008 -s 1008 -E drone -M cem -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_20_1008 -s 1008 -E drone -M tau-mdp -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_20_1008 -s 1008 -E drone -M f-mdp -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_20_1008 -s 1008 -E drone -M rnn -i 20 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_20_1008 -s 1008 -E ant -M ours -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_20_1008 -s 1008 -E ant -M ours -i 20 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_20_1008 -s 1008 -E ant -M cem -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_20_1008 -s 1008 -E ant -M tau-mdp -i 20 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_20_1008 -s 1008 -E ant -M f-mdp -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_20_1008 -s 1008 -E ant -M rnn -i 20 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_20_1009 -s 1009 -E linear -M ours -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_20_1009 -s 1009 -E linear -M ours -i 20 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_20_1009 -s 1009 -E linear -M grad -i 20 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_20_1009 -s 1009 -E linear -M cem -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_20_1009 -s 1009 -E linear -M tau-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_20_1009 -s 1009 -E linear -M f-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_20_1009 -s 1009 -E linear -M rnn -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_20_1009 -s 1009 -E unicycle -M ours -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_20_1009 -s 1009 -E unicycle -M ours -i 20 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_20_1009 -s 1009 -E unicycle -M grad -i 20 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_20_1009 -s 1009 -E unicycle -M cem -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_20_1009 -s 1009 -E unicycle -M tau-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_20_1009 -s 1009 -E unicycle -M f-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_20_1009 -s 1009 -E unicycle -M rnn -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_20_1009 -s 1009 -E panda -M ours -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_20_1009 -s 1009 -E panda -M ours -i 20 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_20_1009 -s 1009 -E panda -M grad -i 20 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_20_1009 -s 1009 -E panda -M cem -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_20_1009 -s 1009 -E panda -M tau-mdp -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_20_1009 -s 1009 -E panda -M f-mdp -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_20_1009 -s 1009 -E panda -M rnn -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_20_1009 -s 1009 -E drone -M ours -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_20_1009 -s 1009 -E drone -M ours -i 20 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_20_1009 -s 1009 -E drone -M grad -i 20 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_20_1009 -s 1009 -E drone -M cem -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_20_1009 -s 1009 -E drone -M tau-mdp -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_20_1009 -s 1009 -E drone -M f-mdp -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_20_1009 -s 1009 -E drone -M rnn -i 20 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_20_1009 -s 1009 -E ant -M ours -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_20_1009 -s 1009 -E ant -M ours -i 20 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_20_1009 -s 1009 -E ant -M cem -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_20_1009 -s 1009 -E ant -M tau-mdp -i 20 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_20_1009 -s 1009 -E ant -M f-mdp -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_20_1009 -s 1009 -E ant -M rnn -i 20 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_20_1010 -s 1010 -E linear -M ours -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_20_1010 -s 1010 -E linear -M ours -i 20 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_20_1010 -s 1010 -E linear -M grad -i 20 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_20_1010 -s 1010 -E linear -M cem -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_20_1010 -s 1010 -E linear -M tau-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_20_1010 -s 1010 -E linear -M f-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_20_1010 -s 1010 -E linear -M rnn -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_20_1010 -s 1010 -E unicycle -M ours -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_20_1010 -s 1010 -E unicycle -M ours -i 20 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_20_1010 -s 1010 -E unicycle -M grad -i 20 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_20_1010 -s 1010 -E unicycle -M cem -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_20_1010 -s 1010 -E unicycle -M tau-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_20_1010 -s 1010 -E unicycle -M f-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_20_1010 -s 1010 -E unicycle -M rnn -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_20_1010 -s 1010 -E panda -M ours -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_20_1010 -s 1010 -E panda -M ours -i 20 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_20_1010 -s 1010 -E panda -M grad -i 20 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_20_1010 -s 1010 -E panda -M cem -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_20_1010 -s 1010 -E panda -M tau-mdp -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_20_1010 -s 1010 -E panda -M f-mdp -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_20_1010 -s 1010 -E panda -M rnn -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_20_1010 -s 1010 -E drone -M ours -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_20_1010 -s 1010 -E drone -M ours -i 20 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_20_1010 -s 1010 -E drone -M grad -i 20 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_20_1010 -s 1010 -E drone -M cem -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_20_1010 -s 1010 -E drone -M tau-mdp -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_20_1010 -s 1010 -E drone -M f-mdp -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_20_1010 -s 1010 -E drone -M rnn -i 20 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_20_1010 -s 1010 -E ant -M ours -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_20_1010 -s 1010 -E ant -M ours -i 20 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_20_1010 -s 1010 -E ant -M cem -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_20_1010 -s 1010 -E ant -M tau-mdp -i 20 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_20_1010 -s 1010 -E ant -M f-mdp -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_20_1010 -s 1010 -E ant -M rnn -i 20 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_20_1011 -s 1011 -E linear -M ours -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_20_1011 -s 1011 -E linear -M ours -i 20 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_20_1011 -s 1011 -E linear -M grad -i 20 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_20_1011 -s 1011 -E linear -M cem -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_20_1011 -s 1011 -E linear -M tau-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_20_1011 -s 1011 -E linear -M f-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_20_1011 -s 1011 -E linear -M rnn -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_20_1011 -s 1011 -E unicycle -M ours -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_20_1011 -s 1011 -E unicycle -M ours -i 20 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_20_1011 -s 1011 -E unicycle -M grad -i 20 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_20_1011 -s 1011 -E unicycle -M cem -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_20_1011 -s 1011 -E unicycle -M tau-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_20_1011 -s 1011 -E unicycle -M f-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_20_1011 -s 1011 -E unicycle -M rnn -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_20_1011 -s 1011 -E panda -M ours -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_20_1011 -s 1011 -E panda -M ours -i 20 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_20_1011 -s 1011 -E panda -M grad -i 20 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_20_1011 -s 1011 -E panda -M cem -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_20_1011 -s 1011 -E panda -M tau-mdp -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_20_1011 -s 1011 -E panda -M f-mdp -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_20_1011 -s 1011 -E panda -M rnn -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_20_1011 -s 1011 -E drone -M ours -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_20_1011 -s 1011 -E drone -M ours -i 20 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_20_1011 -s 1011 -E drone -M grad -i 20 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_20_1011 -s 1011 -E drone -M cem -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_20_1011 -s 1011 -E drone -M tau-mdp -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_20_1011 -s 1011 -E drone -M f-mdp -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_20_1011 -s 1011 -E drone -M rnn -i 20 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_20_1011 -s 1011 -E ant -M ours -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_20_1011 -s 1011 -E ant -M ours -i 20 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_20_1011 -s 1011 -E ant -M cem -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_20_1011 -s 1011 -E ant -M tau-mdp -i 20 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_20_1011 -s 1011 -E ant -M f-mdp -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_20_1011 -s 1011 -E ant -M rnn -i 20 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_20_1012 -s 1012 -E linear -M ours -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_20_1012 -s 1012 -E linear -M ours -i 20 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_20_1012 -s 1012 -E linear -M grad -i 20 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_20_1012 -s 1012 -E linear -M cem -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_20_1012 -s 1012 -E linear -M tau-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_20_1012 -s 1012 -E linear -M f-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_20_1012 -s 1012 -E linear -M rnn -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_20_1012 -s 1012 -E unicycle -M ours -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_20_1012 -s 1012 -E unicycle -M ours -i 20 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_20_1012 -s 1012 -E unicycle -M grad -i 20 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_20_1012 -s 1012 -E unicycle -M cem -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_20_1012 -s 1012 -E unicycle -M tau-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_20_1012 -s 1012 -E unicycle -M f-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_20_1012 -s 1012 -E unicycle -M rnn -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_20_1012 -s 1012 -E panda -M ours -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_20_1012 -s 1012 -E panda -M ours -i 20 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_20_1012 -s 1012 -E panda -M grad -i 20 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_20_1012 -s 1012 -E panda -M cem -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_20_1012 -s 1012 -E panda -M tau-mdp -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_20_1012 -s 1012 -E panda -M f-mdp -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_20_1012 -s 1012 -E panda -M rnn -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_20_1012 -s 1012 -E drone -M ours -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_20_1012 -s 1012 -E drone -M ours -i 20 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_20_1012 -s 1012 -E drone -M grad -i 20 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_20_1012 -s 1012 -E drone -M cem -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_20_1012 -s 1012 -E drone -M tau-mdp -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_20_1012 -s 1012 -E drone -M f-mdp -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_20_1012 -s 1012 -E drone -M rnn -i 20 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_20_1012 -s 1012 -E ant -M ours -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_20_1012 -s 1012 -E ant -M ours -i 20 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_20_1012 -s 1012 -E ant -M cem -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_20_1012 -s 1012 -E ant -M tau-mdp -i 20 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_20_1012 -s 1012 -E ant -M f-mdp -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_20_1012 -s 1012 -E ant -M rnn -i 20 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_20_1013 -s 1013 -E linear -M ours -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_20_1013 -s 1013 -E linear -M ours -i 20 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_20_1013 -s 1013 -E linear -M grad -i 20 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_20_1013 -s 1013 -E linear -M cem -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_20_1013 -s 1013 -E linear -M tau-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_20_1013 -s 1013 -E linear -M f-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_20_1013 -s 1013 -E linear -M rnn -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_20_1013 -s 1013 -E unicycle -M ours -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_20_1013 -s 1013 -E unicycle -M ours -i 20 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_20_1013 -s 1013 -E unicycle -M grad -i 20 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_20_1013 -s 1013 -E unicycle -M cem -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_20_1013 -s 1013 -E unicycle -M tau-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_20_1013 -s 1013 -E unicycle -M f-mdp -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_20_1013 -s 1013 -E unicycle -M rnn -i 20 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_20_1013 -s 1013 -E panda -M ours -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_20_1013 -s 1013 -E panda -M ours -i 20 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_20_1013 -s 1013 -E panda -M grad -i 20 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_20_1013 -s 1013 -E panda -M cem -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_20_1013 -s 1013 -E panda -M tau-mdp -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_20_1013 -s 1013 -E panda -M f-mdp -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_20_1013 -s 1013 -E panda -M rnn -i 20 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_20_1013 -s 1013 -E drone -M ours -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_20_1013 -s 1013 -E drone -M ours -i 20 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_20_1013 -s 1013 -E drone -M grad -i 20 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_20_1013 -s 1013 -E drone -M cem -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_20_1013 -s 1013 -E drone -M tau-mdp -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_20_1013 -s 1013 -E drone -M f-mdp -i 20 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_20_1013 -s 1013 -E drone -M rnn -i 20 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_20_1013 -s 1013 -E ant -M ours -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_20_1013 -s 1013 -E ant -M ours -i 20 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_20_1013 -s 1013 -E ant -M cem -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_20_1013 -s 1013 -E ant -M tau-mdp -i 20 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_20_1013 -s 1013 -E ant -M f-mdp -i 20 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_20_1013 -s 1013 -E ant -M rnn -i 20 -T 2000 --nt 200 --n_chunks 50


##### STL=21, 238 commands
python -m tgpo.train_tgpo -e axis_0lin_0ours_21_1007 -s 1007 -E linear -M ours -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_21_1007 -s 1007 -E linear -M ours -i 21 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_21_1007 -s 1007 -E linear -M grad -i 21 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_21_1007 -s 1007 -E linear -M cem -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_21_1007 -s 1007 -E linear -M tau-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_21_1007 -s 1007 -E linear -M f-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_21_1007 -s 1007 -E linear -M rnn -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_21_1007 -s 1007 -E unicycle -M ours -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_21_1007 -s 1007 -E unicycle -M ours -i 21 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_21_1007 -s 1007 -E unicycle -M grad -i 21 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_21_1007 -s 1007 -E unicycle -M cem -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_21_1007 -s 1007 -E unicycle -M tau-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_21_1007 -s 1007 -E unicycle -M f-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_21_1007 -s 1007 -E unicycle -M rnn -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_21_1007 -s 1007 -E panda -M ours -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_21_1007 -s 1007 -E panda -M ours -i 21 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_21_1007 -s 1007 -E panda -M grad -i 21 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_21_1007 -s 1007 -E panda -M cem -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_21_1007 -s 1007 -E panda -M tau-mdp -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_21_1007 -s 1007 -E panda -M f-mdp -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_21_1007 -s 1007 -E panda -M rnn -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_21_1007 -s 1007 -E drone -M ours -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_21_1007 -s 1007 -E drone -M ours -i 21 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_21_1007 -s 1007 -E drone -M grad -i 21 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_21_1007 -s 1007 -E drone -M cem -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_21_1007 -s 1007 -E drone -M tau-mdp -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_21_1007 -s 1007 -E drone -M f-mdp -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_21_1007 -s 1007 -E drone -M rnn -i 21 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_21_1007 -s 1007 -E ant -M ours -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_21_1007 -s 1007 -E ant -M ours -i 21 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_21_1007 -s 1007 -E ant -M cem -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_21_1007 -s 1007 -E ant -M tau-mdp -i 21 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_21_1007 -s 1007 -E ant -M f-mdp -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_21_1007 -s 1007 -E ant -M rnn -i 21 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_21_1008 -s 1008 -E linear -M ours -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_21_1008 -s 1008 -E linear -M ours -i 21 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_21_1008 -s 1008 -E linear -M grad -i 21 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_21_1008 -s 1008 -E linear -M cem -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_21_1008 -s 1008 -E linear -M tau-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_21_1008 -s 1008 -E linear -M f-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_21_1008 -s 1008 -E linear -M rnn -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_21_1008 -s 1008 -E unicycle -M ours -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_21_1008 -s 1008 -E unicycle -M ours -i 21 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_21_1008 -s 1008 -E unicycle -M grad -i 21 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_21_1008 -s 1008 -E unicycle -M cem -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_21_1008 -s 1008 -E unicycle -M tau-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_21_1008 -s 1008 -E unicycle -M f-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_21_1008 -s 1008 -E unicycle -M rnn -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_21_1008 -s 1008 -E panda -M ours -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_21_1008 -s 1008 -E panda -M ours -i 21 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_21_1008 -s 1008 -E panda -M grad -i 21 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_21_1008 -s 1008 -E panda -M cem -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_21_1008 -s 1008 -E panda -M tau-mdp -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_21_1008 -s 1008 -E panda -M f-mdp -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_21_1008 -s 1008 -E panda -M rnn -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_21_1008 -s 1008 -E drone -M ours -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_21_1008 -s 1008 -E drone -M ours -i 21 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_21_1008 -s 1008 -E drone -M grad -i 21 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_21_1008 -s 1008 -E drone -M cem -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_21_1008 -s 1008 -E drone -M tau-mdp -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_21_1008 -s 1008 -E drone -M f-mdp -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_21_1008 -s 1008 -E drone -M rnn -i 21 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_21_1008 -s 1008 -E ant -M ours -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_21_1008 -s 1008 -E ant -M ours -i 21 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_21_1008 -s 1008 -E ant -M cem -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_21_1008 -s 1008 -E ant -M tau-mdp -i 21 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_21_1008 -s 1008 -E ant -M f-mdp -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_21_1008 -s 1008 -E ant -M rnn -i 21 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_21_1009 -s 1009 -E linear -M ours -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_21_1009 -s 1009 -E linear -M ours -i 21 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_21_1009 -s 1009 -E linear -M grad -i 21 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_21_1009 -s 1009 -E linear -M cem -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_21_1009 -s 1009 -E linear -M tau-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_21_1009 -s 1009 -E linear -M f-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_21_1009 -s 1009 -E linear -M rnn -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_21_1009 -s 1009 -E unicycle -M ours -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_21_1009 -s 1009 -E unicycle -M ours -i 21 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_21_1009 -s 1009 -E unicycle -M grad -i 21 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_21_1009 -s 1009 -E unicycle -M cem -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_21_1009 -s 1009 -E unicycle -M tau-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_21_1009 -s 1009 -E unicycle -M f-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_21_1009 -s 1009 -E unicycle -M rnn -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_21_1009 -s 1009 -E panda -M ours -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_21_1009 -s 1009 -E panda -M ours -i 21 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_21_1009 -s 1009 -E panda -M grad -i 21 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_21_1009 -s 1009 -E panda -M cem -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_21_1009 -s 1009 -E panda -M tau-mdp -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_21_1009 -s 1009 -E panda -M f-mdp -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_21_1009 -s 1009 -E panda -M rnn -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_21_1009 -s 1009 -E drone -M ours -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_21_1009 -s 1009 -E drone -M ours -i 21 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_21_1009 -s 1009 -E drone -M grad -i 21 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_21_1009 -s 1009 -E drone -M cem -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_21_1009 -s 1009 -E drone -M tau-mdp -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_21_1009 -s 1009 -E drone -M f-mdp -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_21_1009 -s 1009 -E drone -M rnn -i 21 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_21_1009 -s 1009 -E ant -M ours -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_21_1009 -s 1009 -E ant -M ours -i 21 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_21_1009 -s 1009 -E ant -M cem -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_21_1009 -s 1009 -E ant -M tau-mdp -i 21 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_21_1009 -s 1009 -E ant -M f-mdp -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_21_1009 -s 1009 -E ant -M rnn -i 21 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_21_1010 -s 1010 -E linear -M ours -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_21_1010 -s 1010 -E linear -M ours -i 21 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_21_1010 -s 1010 -E linear -M grad -i 21 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_21_1010 -s 1010 -E linear -M cem -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_21_1010 -s 1010 -E linear -M tau-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_21_1010 -s 1010 -E linear -M f-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_21_1010 -s 1010 -E linear -M rnn -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_21_1010 -s 1010 -E unicycle -M ours -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_21_1010 -s 1010 -E unicycle -M ours -i 21 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_21_1010 -s 1010 -E unicycle -M grad -i 21 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_21_1010 -s 1010 -E unicycle -M cem -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_21_1010 -s 1010 -E unicycle -M tau-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_21_1010 -s 1010 -E unicycle -M f-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_21_1010 -s 1010 -E unicycle -M rnn -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_21_1010 -s 1010 -E panda -M ours -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_21_1010 -s 1010 -E panda -M ours -i 21 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_21_1010 -s 1010 -E panda -M grad -i 21 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_21_1010 -s 1010 -E panda -M cem -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_21_1010 -s 1010 -E panda -M tau-mdp -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_21_1010 -s 1010 -E panda -M f-mdp -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_21_1010 -s 1010 -E panda -M rnn -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_21_1010 -s 1010 -E drone -M ours -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_21_1010 -s 1010 -E drone -M ours -i 21 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_21_1010 -s 1010 -E drone -M grad -i 21 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_21_1010 -s 1010 -E drone -M cem -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_21_1010 -s 1010 -E drone -M tau-mdp -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_21_1010 -s 1010 -E drone -M f-mdp -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_21_1010 -s 1010 -E drone -M rnn -i 21 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_21_1010 -s 1010 -E ant -M ours -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_21_1010 -s 1010 -E ant -M ours -i 21 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_21_1010 -s 1010 -E ant -M cem -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_21_1010 -s 1010 -E ant -M tau-mdp -i 21 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_21_1010 -s 1010 -E ant -M f-mdp -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_21_1010 -s 1010 -E ant -M rnn -i 21 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_21_1011 -s 1011 -E linear -M ours -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_21_1011 -s 1011 -E linear -M ours -i 21 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_21_1011 -s 1011 -E linear -M grad -i 21 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_21_1011 -s 1011 -E linear -M cem -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_21_1011 -s 1011 -E linear -M tau-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_21_1011 -s 1011 -E linear -M f-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_21_1011 -s 1011 -E linear -M rnn -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_21_1011 -s 1011 -E unicycle -M ours -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_21_1011 -s 1011 -E unicycle -M ours -i 21 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_21_1011 -s 1011 -E unicycle -M grad -i 21 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_21_1011 -s 1011 -E unicycle -M cem -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_21_1011 -s 1011 -E unicycle -M tau-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_21_1011 -s 1011 -E unicycle -M f-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_21_1011 -s 1011 -E unicycle -M rnn -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_21_1011 -s 1011 -E panda -M ours -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_21_1011 -s 1011 -E panda -M ours -i 21 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_21_1011 -s 1011 -E panda -M grad -i 21 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_21_1011 -s 1011 -E panda -M cem -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_21_1011 -s 1011 -E panda -M tau-mdp -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_21_1011 -s 1011 -E panda -M f-mdp -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_21_1011 -s 1011 -E panda -M rnn -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_21_1011 -s 1011 -E drone -M ours -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_21_1011 -s 1011 -E drone -M ours -i 21 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_21_1011 -s 1011 -E drone -M grad -i 21 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_21_1011 -s 1011 -E drone -M cem -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_21_1011 -s 1011 -E drone -M tau-mdp -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_21_1011 -s 1011 -E drone -M f-mdp -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_21_1011 -s 1011 -E drone -M rnn -i 21 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_21_1011 -s 1011 -E ant -M ours -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_21_1011 -s 1011 -E ant -M ours -i 21 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_21_1011 -s 1011 -E ant -M cem -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_21_1011 -s 1011 -E ant -M tau-mdp -i 21 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_21_1011 -s 1011 -E ant -M f-mdp -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_21_1011 -s 1011 -E ant -M rnn -i 21 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_21_1012 -s 1012 -E linear -M ours -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_21_1012 -s 1012 -E linear -M ours -i 21 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_21_1012 -s 1012 -E linear -M grad -i 21 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_21_1012 -s 1012 -E linear -M cem -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_21_1012 -s 1012 -E linear -M tau-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_21_1012 -s 1012 -E linear -M f-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_21_1012 -s 1012 -E linear -M rnn -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_21_1012 -s 1012 -E unicycle -M ours -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_21_1012 -s 1012 -E unicycle -M ours -i 21 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_21_1012 -s 1012 -E unicycle -M grad -i 21 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_21_1012 -s 1012 -E unicycle -M cem -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_21_1012 -s 1012 -E unicycle -M tau-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_21_1012 -s 1012 -E unicycle -M f-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_21_1012 -s 1012 -E unicycle -M rnn -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_21_1012 -s 1012 -E panda -M ours -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_21_1012 -s 1012 -E panda -M ours -i 21 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_21_1012 -s 1012 -E panda -M grad -i 21 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_21_1012 -s 1012 -E panda -M cem -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_21_1012 -s 1012 -E panda -M tau-mdp -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_21_1012 -s 1012 -E panda -M f-mdp -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_21_1012 -s 1012 -E panda -M rnn -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_21_1012 -s 1012 -E drone -M ours -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_21_1012 -s 1012 -E drone -M ours -i 21 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_21_1012 -s 1012 -E drone -M grad -i 21 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_21_1012 -s 1012 -E drone -M cem -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_21_1012 -s 1012 -E drone -M tau-mdp -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_21_1012 -s 1012 -E drone -M f-mdp -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_21_1012 -s 1012 -E drone -M rnn -i 21 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_21_1012 -s 1012 -E ant -M ours -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_21_1012 -s 1012 -E ant -M ours -i 21 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_21_1012 -s 1012 -E ant -M cem -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_21_1012 -s 1012 -E ant -M tau-mdp -i 21 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_21_1012 -s 1012 -E ant -M f-mdp -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_21_1012 -s 1012 -E ant -M rnn -i 21 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_21_1013 -s 1013 -E linear -M ours -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_21_1013 -s 1013 -E linear -M ours -i 21 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_21_1013 -s 1013 -E linear -M grad -i 21 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_21_1013 -s 1013 -E linear -M cem -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_21_1013 -s 1013 -E linear -M tau-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_21_1013 -s 1013 -E linear -M f-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_21_1013 -s 1013 -E linear -M rnn -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_21_1013 -s 1013 -E unicycle -M ours -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_21_1013 -s 1013 -E unicycle -M ours -i 21 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_21_1013 -s 1013 -E unicycle -M grad -i 21 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_21_1013 -s 1013 -E unicycle -M cem -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_21_1013 -s 1013 -E unicycle -M tau-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_21_1013 -s 1013 -E unicycle -M f-mdp -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_21_1013 -s 1013 -E unicycle -M rnn -i 21 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_21_1013 -s 1013 -E panda -M ours -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_21_1013 -s 1013 -E panda -M ours -i 21 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_21_1013 -s 1013 -E panda -M grad -i 21 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_21_1013 -s 1013 -E panda -M cem -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_21_1013 -s 1013 -E panda -M tau-mdp -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_21_1013 -s 1013 -E panda -M f-mdp -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_21_1013 -s 1013 -E panda -M rnn -i 21 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_21_1013 -s 1013 -E drone -M ours -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_21_1013 -s 1013 -E drone -M ours -i 21 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_21_1013 -s 1013 -E drone -M grad -i 21 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_21_1013 -s 1013 -E drone -M cem -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_21_1013 -s 1013 -E drone -M tau-mdp -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_21_1013 -s 1013 -E drone -M f-mdp -i 21 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_21_1013 -s 1013 -E drone -M rnn -i 21 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_21_1013 -s 1013 -E ant -M ours -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_21_1013 -s 1013 -E ant -M ours -i 21 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_21_1013 -s 1013 -E ant -M cem -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_21_1013 -s 1013 -E ant -M tau-mdp -i 21 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_21_1013 -s 1013 -E ant -M f-mdp -i 21 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_21_1013 -s 1013 -E ant -M rnn -i 21 -T 2000 --nt 200 --n_chunks 50


##### STL=22, 238 commands
python -m tgpo.train_tgpo -e axis_0lin_0ours_22_1007 -s 1007 -E linear -M ours -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_22_1007 -s 1007 -E linear -M ours -i 22 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_22_1007 -s 1007 -E linear -M grad -i 22 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_22_1007 -s 1007 -E linear -M cem -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_22_1007 -s 1007 -E linear -M tau-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_22_1007 -s 1007 -E linear -M f-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_22_1007 -s 1007 -E linear -M rnn -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_22_1007 -s 1007 -E unicycle -M ours -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_22_1007 -s 1007 -E unicycle -M ours -i 22 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_22_1007 -s 1007 -E unicycle -M grad -i 22 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_22_1007 -s 1007 -E unicycle -M cem -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_22_1007 -s 1007 -E unicycle -M tau-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_22_1007 -s 1007 -E unicycle -M f-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_22_1007 -s 1007 -E unicycle -M rnn -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_22_1007 -s 1007 -E panda -M ours -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_22_1007 -s 1007 -E panda -M ours -i 22 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_22_1007 -s 1007 -E panda -M grad -i 22 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_22_1007 -s 1007 -E panda -M cem -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_22_1007 -s 1007 -E panda -M tau-mdp -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_22_1007 -s 1007 -E panda -M f-mdp -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_22_1007 -s 1007 -E panda -M rnn -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_22_1007 -s 1007 -E drone -M ours -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_22_1007 -s 1007 -E drone -M ours -i 22 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_22_1007 -s 1007 -E drone -M grad -i 22 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_22_1007 -s 1007 -E drone -M cem -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_22_1007 -s 1007 -E drone -M tau-mdp -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_22_1007 -s 1007 -E drone -M f-mdp -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_22_1007 -s 1007 -E drone -M rnn -i 22 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_22_1007 -s 1007 -E ant -M ours -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_22_1007 -s 1007 -E ant -M ours -i 22 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_22_1007 -s 1007 -E ant -M cem -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_22_1007 -s 1007 -E ant -M tau-mdp -i 22 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_22_1007 -s 1007 -E ant -M f-mdp -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_22_1007 -s 1007 -E ant -M rnn -i 22 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_22_1008 -s 1008 -E linear -M ours -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_22_1008 -s 1008 -E linear -M ours -i 22 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_22_1008 -s 1008 -E linear -M grad -i 22 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_22_1008 -s 1008 -E linear -M cem -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_22_1008 -s 1008 -E linear -M tau-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_22_1008 -s 1008 -E linear -M f-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_22_1008 -s 1008 -E linear -M rnn -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_22_1008 -s 1008 -E unicycle -M ours -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_22_1008 -s 1008 -E unicycle -M ours -i 22 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_22_1008 -s 1008 -E unicycle -M grad -i 22 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_22_1008 -s 1008 -E unicycle -M cem -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_22_1008 -s 1008 -E unicycle -M tau-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_22_1008 -s 1008 -E unicycle -M f-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_22_1008 -s 1008 -E unicycle -M rnn -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_22_1008 -s 1008 -E panda -M ours -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_22_1008 -s 1008 -E panda -M ours -i 22 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_22_1008 -s 1008 -E panda -M grad -i 22 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_22_1008 -s 1008 -E panda -M cem -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_22_1008 -s 1008 -E panda -M tau-mdp -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_22_1008 -s 1008 -E panda -M f-mdp -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_22_1008 -s 1008 -E panda -M rnn -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_22_1008 -s 1008 -E drone -M ours -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_22_1008 -s 1008 -E drone -M ours -i 22 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_22_1008 -s 1008 -E drone -M grad -i 22 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_22_1008 -s 1008 -E drone -M cem -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_22_1008 -s 1008 -E drone -M tau-mdp -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_22_1008 -s 1008 -E drone -M f-mdp -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_22_1008 -s 1008 -E drone -M rnn -i 22 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_22_1008 -s 1008 -E ant -M ours -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_22_1008 -s 1008 -E ant -M ours -i 22 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_22_1008 -s 1008 -E ant -M cem -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_22_1008 -s 1008 -E ant -M tau-mdp -i 22 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_22_1008 -s 1008 -E ant -M f-mdp -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_22_1008 -s 1008 -E ant -M rnn -i 22 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_22_1009 -s 1009 -E linear -M ours -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_22_1009 -s 1009 -E linear -M ours -i 22 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_22_1009 -s 1009 -E linear -M grad -i 22 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_22_1009 -s 1009 -E linear -M cem -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_22_1009 -s 1009 -E linear -M tau-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_22_1009 -s 1009 -E linear -M f-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_22_1009 -s 1009 -E linear -M rnn -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_22_1009 -s 1009 -E unicycle -M ours -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_22_1009 -s 1009 -E unicycle -M ours -i 22 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_22_1009 -s 1009 -E unicycle -M grad -i 22 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_22_1009 -s 1009 -E unicycle -M cem -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_22_1009 -s 1009 -E unicycle -M tau-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_22_1009 -s 1009 -E unicycle -M f-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_22_1009 -s 1009 -E unicycle -M rnn -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_22_1009 -s 1009 -E panda -M ours -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_22_1009 -s 1009 -E panda -M ours -i 22 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_22_1009 -s 1009 -E panda -M grad -i 22 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_22_1009 -s 1009 -E panda -M cem -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_22_1009 -s 1009 -E panda -M tau-mdp -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_22_1009 -s 1009 -E panda -M f-mdp -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_22_1009 -s 1009 -E panda -M rnn -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_22_1009 -s 1009 -E drone -M ours -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_22_1009 -s 1009 -E drone -M ours -i 22 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_22_1009 -s 1009 -E drone -M grad -i 22 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_22_1009 -s 1009 -E drone -M cem -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_22_1009 -s 1009 -E drone -M tau-mdp -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_22_1009 -s 1009 -E drone -M f-mdp -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_22_1009 -s 1009 -E drone -M rnn -i 22 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_22_1009 -s 1009 -E ant -M ours -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_22_1009 -s 1009 -E ant -M ours -i 22 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_22_1009 -s 1009 -E ant -M cem -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_22_1009 -s 1009 -E ant -M tau-mdp -i 22 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_22_1009 -s 1009 -E ant -M f-mdp -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_22_1009 -s 1009 -E ant -M rnn -i 22 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_22_1010 -s 1010 -E linear -M ours -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_22_1010 -s 1010 -E linear -M ours -i 22 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_22_1010 -s 1010 -E linear -M grad -i 22 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_22_1010 -s 1010 -E linear -M cem -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_22_1010 -s 1010 -E linear -M tau-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_22_1010 -s 1010 -E linear -M f-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_22_1010 -s 1010 -E linear -M rnn -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_22_1010 -s 1010 -E unicycle -M ours -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_22_1010 -s 1010 -E unicycle -M ours -i 22 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_22_1010 -s 1010 -E unicycle -M grad -i 22 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_22_1010 -s 1010 -E unicycle -M cem -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_22_1010 -s 1010 -E unicycle -M tau-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_22_1010 -s 1010 -E unicycle -M f-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_22_1010 -s 1010 -E unicycle -M rnn -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_22_1010 -s 1010 -E panda -M ours -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_22_1010 -s 1010 -E panda -M ours -i 22 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_22_1010 -s 1010 -E panda -M grad -i 22 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_22_1010 -s 1010 -E panda -M cem -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_22_1010 -s 1010 -E panda -M tau-mdp -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_22_1010 -s 1010 -E panda -M f-mdp -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_22_1010 -s 1010 -E panda -M rnn -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_22_1010 -s 1010 -E drone -M ours -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_22_1010 -s 1010 -E drone -M ours -i 22 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_22_1010 -s 1010 -E drone -M grad -i 22 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_22_1010 -s 1010 -E drone -M cem -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_22_1010 -s 1010 -E drone -M tau-mdp -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_22_1010 -s 1010 -E drone -M f-mdp -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_22_1010 -s 1010 -E drone -M rnn -i 22 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_22_1010 -s 1010 -E ant -M ours -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_22_1010 -s 1010 -E ant -M ours -i 22 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_22_1010 -s 1010 -E ant -M cem -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_22_1010 -s 1010 -E ant -M tau-mdp -i 22 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_22_1010 -s 1010 -E ant -M f-mdp -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_22_1010 -s 1010 -E ant -M rnn -i 22 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_22_1011 -s 1011 -E linear -M ours -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_22_1011 -s 1011 -E linear -M ours -i 22 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_22_1011 -s 1011 -E linear -M grad -i 22 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_22_1011 -s 1011 -E linear -M cem -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_22_1011 -s 1011 -E linear -M tau-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_22_1011 -s 1011 -E linear -M f-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_22_1011 -s 1011 -E linear -M rnn -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_22_1011 -s 1011 -E unicycle -M ours -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_22_1011 -s 1011 -E unicycle -M ours -i 22 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_22_1011 -s 1011 -E unicycle -M grad -i 22 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_22_1011 -s 1011 -E unicycle -M cem -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_22_1011 -s 1011 -E unicycle -M tau-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_22_1011 -s 1011 -E unicycle -M f-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_22_1011 -s 1011 -E unicycle -M rnn -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_22_1011 -s 1011 -E panda -M ours -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_22_1011 -s 1011 -E panda -M ours -i 22 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_22_1011 -s 1011 -E panda -M grad -i 22 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_22_1011 -s 1011 -E panda -M cem -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_22_1011 -s 1011 -E panda -M tau-mdp -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_22_1011 -s 1011 -E panda -M f-mdp -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_22_1011 -s 1011 -E panda -M rnn -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_22_1011 -s 1011 -E drone -M ours -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_22_1011 -s 1011 -E drone -M ours -i 22 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_22_1011 -s 1011 -E drone -M grad -i 22 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_22_1011 -s 1011 -E drone -M cem -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_22_1011 -s 1011 -E drone -M tau-mdp -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_22_1011 -s 1011 -E drone -M f-mdp -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_22_1011 -s 1011 -E drone -M rnn -i 22 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_22_1011 -s 1011 -E ant -M ours -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_22_1011 -s 1011 -E ant -M ours -i 22 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_22_1011 -s 1011 -E ant -M cem -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_22_1011 -s 1011 -E ant -M tau-mdp -i 22 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_22_1011 -s 1011 -E ant -M f-mdp -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_22_1011 -s 1011 -E ant -M rnn -i 22 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_22_1012 -s 1012 -E linear -M ours -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_22_1012 -s 1012 -E linear -M ours -i 22 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_22_1012 -s 1012 -E linear -M grad -i 22 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_22_1012 -s 1012 -E linear -M cem -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_22_1012 -s 1012 -E linear -M tau-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_22_1012 -s 1012 -E linear -M f-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_22_1012 -s 1012 -E linear -M rnn -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_22_1012 -s 1012 -E unicycle -M ours -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_22_1012 -s 1012 -E unicycle -M ours -i 22 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_22_1012 -s 1012 -E unicycle -M grad -i 22 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_22_1012 -s 1012 -E unicycle -M cem -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_22_1012 -s 1012 -E unicycle -M tau-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_22_1012 -s 1012 -E unicycle -M f-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_22_1012 -s 1012 -E unicycle -M rnn -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_22_1012 -s 1012 -E panda -M ours -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_22_1012 -s 1012 -E panda -M ours -i 22 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_22_1012 -s 1012 -E panda -M grad -i 22 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_22_1012 -s 1012 -E panda -M cem -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_22_1012 -s 1012 -E panda -M tau-mdp -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_22_1012 -s 1012 -E panda -M f-mdp -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_22_1012 -s 1012 -E panda -M rnn -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_22_1012 -s 1012 -E drone -M ours -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_22_1012 -s 1012 -E drone -M ours -i 22 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_22_1012 -s 1012 -E drone -M grad -i 22 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_22_1012 -s 1012 -E drone -M cem -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_22_1012 -s 1012 -E drone -M tau-mdp -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_22_1012 -s 1012 -E drone -M f-mdp -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_22_1012 -s 1012 -E drone -M rnn -i 22 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_22_1012 -s 1012 -E ant -M ours -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_22_1012 -s 1012 -E ant -M ours -i 22 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_22_1012 -s 1012 -E ant -M cem -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_22_1012 -s 1012 -E ant -M tau-mdp -i 22 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_22_1012 -s 1012 -E ant -M f-mdp -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_22_1012 -s 1012 -E ant -M rnn -i 22 -T 2000 --nt 200 --n_chunks 50
python -m tgpo.train_tgpo -e axis_0lin_0ours_22_1013 -s 1013 -E linear -M ours -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_1oursB_22_1013 -s 1013 -E linear -M ours -i 22 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_0lin_2grad_22_1013 -s 1013 -E linear -M grad -i 22 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_0lin_3cem_22_1013 -s 1013 -E linear -M cem -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_4taumdp_22_1013 -s 1013 -E linear -M tau-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_6fmdp_22_1013 -s 1013 -E linear -M f-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_0lin_5rnn_22_1013 -s 1013 -E linear -M rnn -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_0ours_22_1013 -s 1013 -E unicycle -M ours -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_1oursB_22_1013 -s 1013 -E unicycle -M ours -i 22 -T 1000 --oursB
python -m tgpo.train_tgpo -e axis_1car_2grad_22_1013 -s 1013 -E unicycle -M grad -i 22 -T 1000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_1car_3cem_22_1013 -s 1013 -E unicycle -M cem -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_4taumdp_22_1013 -s 1013 -E unicycle -M tau-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_6fmdp_22_1013 -s 1013 -E unicycle -M f-mdp -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_1car_5rnn_22_1013 -s 1013 -E unicycle -M rnn -i 22 -T 1000
python -m tgpo.train_tgpo -e axis_2arm_0ours_22_1013 -s 1013 -E panda -M ours -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_1oursB_22_1013 -s 1013 -E panda -M ours -i 22 -T 2000 --oursB
python -m tgpo.train_tgpo -e axis_2arm_2grad_22_1013 -s 1013 -E panda -M grad -i 22 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_2arm_3cem_22_1013 -s 1013 -E panda -M cem -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_4taumdp_22_1013 -s 1013 -E panda -M tau-mdp -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_6fmdp_22_1013 -s 1013 -E panda -M f-mdp -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_2arm_5rnn_22_1013 -s 1013 -E panda -M rnn -i 22 -T 2000
python -m tgpo.train_tgpo -e axis_3drone_0ours_22_1013 -s 1013 -E drone -M ours -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_1oursB_22_1013 -s 1013 -E drone -M ours -i 22 -T 4000 --oursB
python -m tgpo.train_tgpo -e axis_3drone_2grad_22_1013 -s 1013 -E drone -M grad -i 22 -T 4000 --lr 2e-4
python -m tgpo.train_tgpo -e axis_3drone_3cem_22_1013 -s 1013 -E drone -M cem -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_4taumdp_22_1013 -s 1013 -E drone -M tau-mdp -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_6fmdp_22_1013 -s 1013 -E drone -M f-mdp -i 22 -T 4000
python -m tgpo.train_tgpo -e axis_3drone_5rnn_22_1013 -s 1013 -E drone -M rnn -i 22 -T 4000
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_0ours_22_1013 -s 1013 -E ant -M ours -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_1oursB_22_1013 -s 1013 -E ant -M ours -i 22 -T 2000 --nt 200 --n_chunks 50 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_3cem_22_1013 -s 1013 -E ant -M cem -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_4taumdp_22_1013 -s 1013 -E ant -M tau-mdp -i 22 -T 2000 --nt 200 --n_chunks 200
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_6fmdp_22_1013 -s 1013 -E ant -M f-mdp -i 22 -T 2000 --nt 200 --n_chunks 50
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e axis_4ant_5rnn_22_1013 -s 1013 -E ant -M rnn -i 22 -T 2000 --nt 200 --n_chunks 50


