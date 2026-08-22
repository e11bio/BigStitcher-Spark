/*-
 * #%L
 * Spark-based parallel BigStitcher project.
 * %%
 * Copyright (C) 2021 - 2024 Developers.
 * %%
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as
 * published by the Free Software Foundation, either version 2 of the
 * License, or (at your option) any later version.
 * 
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 * 
 * You should have received a copy of the GNU General Public
 * License along with this program.  If not, see
 * <http://www.gnu.org/licenses/gpl-2.0.html>.
 * #L%
 */
package net.preibisch.bigstitcher.spark;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.concurrent.ForkJoinPool;

import mpicbg.spim.data.registration.ViewRegistration;
import mpicbg.spim.data.registration.ViewTransform;
import mpicbg.spim.data.registration.ViewTransformAffine;
import mpicbg.spim.data.sequence.ViewId;
import net.imglib2.realtransform.AffineTransform3D;

/**
 * Minimal reproduction of the ViewRegistration race in
 * Solver.setupPointMatchesFromInterestPoints.
 *
 * ViewRegistration.updateModel() resets ONE shared AffineTransform3D to identity and
 * re-concatenates the transform list into it; getModel() hands out that same instance.
 * Solver resolves the models INSIDE a parallelStream over view PAIRS, so every view that
 * takes part in more than one pair has its model rebuilt and read concurrently, and the
 * interest points of that view enter the global solve multiply- or partially-transformed.
 *
 * Prints the failure rate of the current pattern and of the fix.
 */
public class TestSolverViewRegistrationRace
{
	private static final int NUM_VIEWS = 8;
	private static final int NUM_TRIALS = 20;

	public static void main( final String[] args )
	{
		System.out.println( "resolved inside the parallel loop (current): " + run( false ) );
		System.out.println( "resolved once, sequentially (fixed):        " + run( true ) );
	}

	private static String run( final boolean fixed )
	{
		int badTrials = 0, badTransforms = 0, transforms = 0;
		String firstError = null;

		for ( int trial = 0; trial < NUM_TRIALS; ++trial )
		{
			final ArrayList< ViewId > viewIds = new ArrayList<>();
			final HashMap< ViewId, ViewRegistration > registrations = registrations( viewIds );

			// ground truth: resolve sequentially, no concurrency involved
			final HashMap< ViewId, double[] > expected = new HashMap<>();
			// the fix: private copies, resolved once before the parallel loop
			final HashMap< ViewId, AffineTransform3D > viewModels = new HashMap<>();

			for ( final ViewId viewId : viewIds )
			{
				final ViewRegistration vr = registrations.get( viewId );
				vr.updateModel();
				expected.put( viewId, vr.getModel().getRowPackedCopy() );
				viewModels.put( viewId, vr.getModel().copy() );
			}

			// Solver's access pattern: all pairs of views, in parallel
			final ArrayList< ViewId[] > tasks = new ArrayList<>();

			for ( int i = 0; i < NUM_VIEWS - 1; ++i )
				for ( int j = i + 1; j < NUM_VIEWS; ++j )
					tasks.add( new ViewId[] { viewIds.get( i ), viewIds.get( j ) } );

			final ArrayList< String > errors = new ArrayList<>();
			final ForkJoinPool pool = new ForkJoinPool( Math.max( 32, Runtime.getRuntime().availableProcessors() ) );

			try
			{
				pool.submit( () -> tasks.parallelStream().forEach( pair ->
				{
					final AffineTransform3D mA, mB;

					if ( fixed )
					{
						mA = viewModels.get( pair[ 0 ] );
						mB = viewModels.get( pair[ 1 ] );
					}
					else
					{
						final ViewRegistration vRegA = registrations.get( pair[ 0 ] );
						final ViewRegistration vRegB = registrations.get( pair[ 1 ] );

						vRegA.updateModel(); vRegB.updateModel();
						mA = vRegA.getModel();
						mB = vRegB.getModel();
					}

					// what the interest points of this pair get transformed with
					check( errors, pair[ 0 ], mA.getRowPackedCopy(), expected.get( pair[ 0 ] ) );
					check( errors, pair[ 1 ], mB.getRowPackedCopy(), expected.get( pair[ 1 ] ) );
				} ) ).get();
			}
			catch ( final Exception e )
			{
				throw new RuntimeException( e );
			}
			finally
			{
				pool.shutdown();
			}

			transforms += 2 * tasks.size();
			badTransforms += errors.size();

			if ( !errors.isEmpty() )
			{
				++badTrials;

				if ( firstError == null )
					firstError = errors.get( 0 );
			}
		}

		return badTrials + "/" + NUM_TRIALS + " trials raced, " + badTransforms + " of " + transforms
				+ " transforms wrong" + ( firstError == null ? "" : " (e.g. " + firstError + ")" );
	}

	/** one ViewRegistration per view: stage translation + calibration, as BigStitcher writes them */
	private static HashMap< ViewId, ViewRegistration > registrations( final ArrayList< ViewId > viewIds )
	{
		final HashMap< ViewId, ViewRegistration > registrations = new HashMap<>();

		for ( int v = 0; v < NUM_VIEWS; ++v )
		{
			final AffineTransform3D stage = new AffineTransform3D();
			stage.set( 8297.0 + 100 * v, 0, 3 );
			stage.set( -30667.0, 1, 3 );
			stage.set( 20793.8, 2, 3 );

			final AffineTransform3D calibration = new AffineTransform3D();
			calibration.set( 1.2308, 2, 2 );

			final ArrayList< ViewTransform > transforms = new ArrayList<>();
			transforms.add( new ViewTransformAffine( "stage-translation", stage ) );
			transforms.add( new ViewTransformAffine( "calibration", calibration ) );

			final ViewId viewId = new ViewId( 0, v );
			registrations.put( viewId, new ViewRegistration( 0, v, transforms ) );
			viewIds.add( viewId );
		}

		return registrations;
	}

	private static void check( final ArrayList< String > errors, final ViewId viewId, final double[] actual, final double[] expected )
	{
		for ( int i = 0; i < expected.length; ++i )
			if ( Math.abs( actual[ i ] - expected[ i ] ) > 1e-6 )
			{
				synchronized ( errors )
				{
					errors.add( "setup " + viewId.getViewSetupId() + " matrix element " + i
							+ " = " + actual[ i ] + ", expected " + expected[ i ] );
				}
				return;
			}
	}
}
